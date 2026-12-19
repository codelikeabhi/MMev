import json
import sys

import pytest
from fastapi.testclient import TestClient

from mmev import MMev
from mmev.audit import LocalServer, audit, failures
from mmev.cli import main
from mmev.evaluation import labeled
from mmev.server import create_app


def case(text, yes, pair=None, instructions="private instructions"):
    return {
        "pair_id": pair,
        "input": text,
        "questions": {"private_key": {"type": "noul", "instructions": instructions, "label": yes}},
    }


def scorer(*values):
    def score(parts, question):
        assert "label" not in question.model_dump()
        return {"false": 0.0, "true": values[int(parts[0][-1])]}

    return MMev.from_scorer("example", score)


def cases():
    return [
        labeled(case("private_0", False, "flip")),
        labeled(case("private_1", True, "flip")),
        labeled(case("private_2", True, "stable")),
        labeled(case("private_3", True, "stable")),
    ]


def test_new_errors_despite_equal_accuracy_and_confidence_only_changes():
    baseline = audit(scorer(-5, 5, -0.1, -5), cases())
    next_run = audit(scorer(5, 5, -5, 5), cases(), against=json.loads(json.dumps(baseline)))
    assert "private" not in json.dumps(next_run)
    assert baseline["summary"]["accuracy"] == next_run["summary"]["accuracy"] == 0.5
    assert baseline["summary"]["accepted"] == 3
    assert baseline["summary"]["accepted_errors"] == 1
    assert next_run["summary"]["accepted_errors"] == 2
    diff = next_run["comparison"]
    assert diff["changed_winners"] == 2
    assert diff["regressions"] == diff["improvements"] == 1
    assert diff["new_accepted_errors"] == 2
    assert diff["previously_correct"] == 1
    assert diff["previous_accepted"] == 3
    assert [
        (row["record"], row["question"], row["previously_correct"]) for row in diff["locations"]
    ] == [(1, 1, True), (3, 1, False)]
    assert next_run["pairs"] == {
        "question_pairs": 2,
        "both_correct": 0,
        "accuracy": 0,
        "expected_changes": 1,
        "missed_changes": 1,
        "unexpected_changes": 1,
    }
    assert failures(
        next_run, max_new_errors=1, min_coverage=1, max_error_rate=0.5, min_pair_accuracy=0.5
    ) == ["max_new_errors", "min_pair_accuracy"]
    assert failures(next_run, max_new_errors=2) == []


def test_no_accepted_items_and_no_pairs_fail_closed():
    report = audit(scorer(0), [labeled(case("s0", True))])
    assert report["summary"]["review"] == 1
    assert report["summary"]["error_rate"] is None
    assert failures(report, min_coverage=0.01, max_error_rate=1, min_pair_accuracy=0.1) == [
        "min_coverage",
        "max_error_rate",
        "min_pair_accuracy",
    ]
    assert audit(scorer(0), [labeled(case("s0", False))], threshold=0.5)["summary"]["accepted"] == 1
    with pytest.raises(ValueError, match="requires"):
        failures(report, max_new_errors=0)
    with pytest.raises(ValueError, match="empty"):
        audit(scorer(0), [])


def test_reference_must_match():
    engine = scorer(-3, 3, 3, 3)
    baseline = audit(engine, cases())
    other = cases()
    other[0].targets["private_key"] = [0, 1]
    changed_input = cases()
    changed_input[0].request.input = "edited0"
    for rows in (other, changed_input, cases()[::-1], cases()[:2]):
        with pytest.raises(ValueError, match="same ordered"):
            audit(engine, rows, against=baseline)
    with pytest.raises(ValueError, match="same ordered"):
        audit(engine, cases(), against=baseline, threshold=0.8)
    for change in (
        {"winner": 2},
        {"confidence": float("nan")},
        {"question": 5},
        {"confidence": 0.1},
    ):
        bad = audit(engine, cases())
        bad["decisions"][0].update(change)
        with pytest.raises(ValueError):
            audit(engine, cases(), against=bad)
    assert audit(engine, cases(), against=baseline)["comparison"]["new_accepted_errors"] == 0


@pytest.mark.parametrize(
    "rows",
    [
        [case("s0", True, "p")],
        [case("s0", True, "p"), case("s0", False, "p")],
        [case("s0", True, "p"), case("s1", True, "p", "other")],
        [case("s0", True, "p"), case("s1", True, "p"), case("s2", False, "p")],
        [case("s0", True, False)],
    ],
)
def test_bad_pairs(rows):
    with pytest.raises(ValueError):
        audit(scorer(1, 1, 1), map(labeled, rows))


def test_multi_question_pairs_and_labels_never_sent(monkeypatch):
    engine = scorer(-5, 5)
    client = TestClient(create_app(engine))
    server = LocalServer(8009)

    def call(path, request=None):
        if request is None:
            return client.get(path).json()
        assert (
            "pair_id" not in request.model_dump_json() and "label" not in request.model_dump_json()
        )
        return client.post(path, json=request.model_dump()).json()

    monkeypatch.setattr(server, "_call", call)
    rows = [case("s0", False, "id"), case("s1", True, "id")]
    for row in rows:
        row["questions"]["other"] = {**row["questions"]["private_key"], "label": True}
    result = audit(server, map(labeled, rows))
    assert result["pairs"]["accuracy"] == 0.5
    assert result["pairs"]["expected_changes"] == 1
    assert result["pairs"]["unexpected_changes"] == 1
    assert result["model"] == engine.info()


def test_cli_gate_and_no_overwrite(tmp_path, monkeypatch, capsys):
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(case("private_0", True)))
    out = tmp_path / "ref.json"

    def invoke(value, *args):
        monkeypatch.setattr("mmev.cli.MMev", lambda *a, **k: scorer(value))
        monkeypatch.setattr(sys, "argv", ["mmev", "audit", str(path), *map(str, args)])
        main()

    invoke(5, "--save", out)
    assert "decisions" not in json.loads(capsys.readouterr().out)
    original = out.read_bytes()
    with pytest.raises(SystemExit) as exc:
        invoke(-5, "--against", out, "--max-new-errors", 0)
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["failed_checks"] == ["max_new_errors"]
    for args in [
        ("--save", out),
        ("--max-new-errors", 0),
        ("--server-port", 8009, "--device", "cpu"),
    ]:
        with pytest.raises(SystemExit) as exc:
            invoke(0, *args)
        assert exc.value.code == 2
    assert out.read_bytes() == original
