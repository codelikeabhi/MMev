import importlib.util
from pathlib import Path

import pytest

from mmev.mlx import calendar_fact

spec = importlib.util.spec_from_file_location(
    "transfer", Path(__file__).parents[1] / "benchmarks" / "transfer.py"
)
transfer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transfer)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("2024-02-28 and March 1, 2024", "March 1, 2024 is 2 calendar days after 2024-02-28."),
        ("May 1, 2026 or 2026-04-30", "2026-04-30 is 1 calendar day before May 1, 2026."),
        ("April 1, 2010 = 2010-04-01", "April 1, 2010 and 2010-04-01 are the same calendar date."),
        ("2025-02-29 / 2025-03-01", ""),
        ("2026-01-01", ""),
        ("2026-01-01 to 2026-01-02 to 2026-01-03", ""),
        ("04/05/26 or 05/04/26", ""),
    ],
)
def test_calendar(query, expected):
    assert calendar_fact(query) == expected


def case(key, variant, label):
    return dict(
        state="test",
        questions=dict(q=dict(type="noul", instructions="True?", src="a", label=label)),
        _meta=dict(group_id=key, variant=variant),
    )


def test_matched_clean_and_variants():
    rows = [case("x", "clean", True), case("x", "clean", False), case("x", "permuted", False)]
    base = [[0.7, 0.3], [0.9, 0.1], [0.9, 0.1]]
    other = [[0.3, 0.7], [0.1, 0.9], [0.1, 0.9]]
    result = transfer.summarize("kev-transfer-dev", rows, zip(base, other, strict=True), True)
    assert result["baseline"]["groups"] == 1
    assert result["baseline"]["tasks"]["a"]["questions"] == 2
    assert result["calendar"]["variants"]["permuted"]["accuracy"] == 0
    assert result["comparison"] == dict(changed=2, fixed=1, broken=1, delta_ci95=[0.0, 0.0])
    with pytest.raises(ValueError):
        transfer.report(rows, base[:-1])
    with pytest.raises(ValueError):
        transfer.report(rows, [[0, 0], *base[1:]])


def test_fit_on_clean_development_only():
    rows = [case("x", "clean", True), case("y", "permuted", True)]
    scores = [(None, [0.2, 0.8]), (None, [1, 0])]
    t = transfer.calibrate(rows, scores)
    assert t == transfer.calibrate(rows[:1], scores[:1])
    p = transfer.rescale([0.2, 0.8], t)
    assert p[1] > 0.8 and sum(p) == pytest.approx(1)


def test_transfer_charts_keep_splits_separate():
    import json

    root = Path(__file__).parents[1]
    spec = importlib.util.spec_from_file_location(
        "chart", root / "benchmarks" / "transfer_chart.py"
    )
    chart = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(chart)
    directory = root / "results" / "transfer-v4"

    def load(key):
        return json.loads((directory / (key + ".json")).read_text())

    refs = load("references")
    for split, suffix in [("development", "dev"), ("test", "test")]:
        reports = [load(engine + "-" + suffix) for engine in ("gemma", "qwen", "policy")]
        svg = chart.draw(refs, *reports, split)
        assert svg == (directory / (split + ".svg")).read_text()
        assert (">Jev</text>" in svg) == (split == "development")
    with pytest.raises(ValueError, match="split"):
        chart.draw(refs, load("gemma-dev"), load("qwen-test"), load("policy-test"), "test")
    with pytest.raises(ValueError, match="baseline"):
        chart.draw(refs, load("gemma-test"), load("qwen-test"), load("gemma-test"), "test")


def test_policy_reports_require_development_and_keep_whole_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    import decision_checks as checks

    rows = [case("x", "clean", True), case("x", "clean", False), case("x", "permuted", False)]
    outputs = [([0.75, 0.25], "true"), ([0.75, 0.25], None), ([0.75, 0.25], "true")]
    dev = checks.policy_report("kev-transfer-dev", rows, outputs)
    assert dev["confidence_from_transfer_dev"] == pytest.approx(2 / 3)
    assert dev["complete_groups"] == dict(groups=1, baseline=0, candidate=1)
    assert dev["clean_rules"] == dev["correct_rules"] == 1
    assert dev["comparison"]["fixed"] == 1
    assert dev["candidate"]["variants"]["permuted"]["correct"] == 0
    assert dev["distinct_inputs"]["baseline"]["questions"] == 1
    with pytest.raises(ValueError, match="development"):
        checks.policy_report("kev-transfer-test", rows, outputs)
    with pytest.raises(ValueError, match="development"):
        checks.tool_report("kev-devtools", rows, [(p, p) for p, _ in outputs])
    with pytest.raises(ValueError, match="Insufficient"):
        checks.fit_confidence(rows, ["false", None, None])


def test_tool_report_and_leakage_guard(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    import decision_checks as checks

    rows = [case("x", "clean", True)]
    predictions = [([0.75, 0.25], [0.25, 0.75])]
    dev = checks.tool_report(checks.TOOL_DEV, rows, predictions)
    assert dev["correct_by_action"]["true"] == dict(questions=1, baseline=0, candidate=1)
    monkeypatch.setattr(checks, "load_rows", lambda suite, cache: rows)
    monkeypatch.setattr(checks, "jev_reference", lambda suite, cache, tasks: {})
    with pytest.raises(ValueError, match="Identical clean inputs"):
        checks.run(tmp_path, tmp_path, lambda suite, rows: predictions, tools=True)


def test_extra_benchmark_data_is_pinned(tmp_path):
    from mmev.benchmarks import pinned_data

    (tmp_path / "demo.jsonl").write_text("modified")
    with pytest.raises(ValueError, match="Unexpected data"):
        pinned_data("demo", tmp_path, "https://example.org/demo.jsonl", "wrong")


def test_published_checks_are_matched_and_use_development_calibration(monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    import decision_checks as checks

    directory = Path(__file__).parents[1] / "results" / "transfer-v4"

    def load(name):
        return json.loads((directory / f"{name}.json").read_text())

    policy = load("policy-dev")
    tools = load("when2call-dev")
    for track, expected in (("policy", 656), ("contrastive", 160), ("when2call", 150)):
        for split in ("dev", "test"):
            item = load(f"{track}-{split}")
            assert item["sha256"] == (checks.EXTRA | checks.SUITES)[item["suite"]][1]
            base = item["baseline"]["variants"]["clean"]
            changed = item["candidate"]["variants"]["clean"]
            delta = item["comparison"]
            assert base["questions"] == changed["questions"] == expected
            assert changed["correct"] - base["correct"] == delta["fixed"] - delta["broken"]
            assert changed["correct"] == item["candidate_calibrated"]["correct"]
            if track == "when2call":
                assert item["temperatures_from_tool_dev"] == tools["temperatures_from_tool_dev"]
                assert (
                    sum(v["candidate"] for v in item["correct_by_action"].values())
                    == changed["correct"]
                )
            else:
                for key in ("confidence_from_transfer_dev", "temperature_from_transfer_dev"):
                    assert item[key] == policy[key]
            if split == "dev" and track != "policy":
                ref = item["jev_development"]
                assert ref["questions"] == expected
                assert ref["correct"] == sum(v["correct"] for v in ref["tasks"].values())
                assert ref["tasks"].keys() == item["candidate"]["tasks"].keys()
            else:
                assert "jev_development" not in item
