import json
from collections import defaultdict
from pathlib import Path
from xml.etree import ElementTree

import pytest

ROOT = Path(__file__).parents[1]
PUBLIC = ROOT / "results/zero-shot"


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))


def test_reproduce_figure_and_counts():
    from zero_shot import PANELS, WEIGHTS
    from zero_shot_chart import render

    report = json.loads((PUBLIC / "report.json").read_text())
    followup = json.loads((PUBLIC / "october.json").read_text())
    assert report["weights_sha256"] == WEIGHTS
    assert set(report["panels"]) == set(PANELS)
    chart = render(report, followup)
    assert chart == (PUBLIC / "accuracy.svg").read_text()
    ElementTree.fromstring(chart)
    assert sum(p["requests"] for p in report["panels"].values()) == 762
    for panel in report["panels"].values():
        for source in panel["sources"].values():
            first, second = source["direct"], source["balanced"]
            assert first["correct"] + source["fixed"] - source["broken"] == second["correct"]
            for method in (first, second):
                assert sum(method["predicted"].values()) == method["questions"]
    with pytest.raises(ValueError, match="same model"):
        render(report, {**followup, "revision": "another"})


def test_event_months_have_no_overlap_and_neither_file_identifies_label(tmp_path):
    from cross_file import FIELD
    from fresh_events import build
    from zero_shot import fingerprint

    demo = json.loads((ROOT / "mmev/playground/samples/match.json").read_text())
    assert FIELD.model_dump() == demo["field"]
    reports = [json.loads((PUBLIC / f"{file}.json").read_text()) for file in ("report", "october")]
    used = set()
    for october, report in enumerate(reports):
        rows = build(tmp_path, october=bool(october))
        panel = report if october else report["panels"]["events"]
        assert fingerprint(rows) == panel["manifest_sha256"]
        mixed = [r for r in rows if len(r["files"]) == 2]
        assert len(mixed) == 100
        labels = defaultdict(list)
        grouped = defaultdict(set)
        for r in mixed:
            for name in r["files"]:
                labels[name].append(r["questions"]["hemisphere"]["label"])
                grouped[name].add(r["group_id"])
        assert len(labels) == 100
        assert all(sorted(v) == ["Different", "Same"] for v in labels.values())
        assert all(len(v) == 1 for v in grouped.values())
        ids = {Path(name).stem for name in labels}
        assert not ids & used
        used.update(ids)
        if october:
            for row, record in zip(mixed[:2], ["reading-1.json", "reading-2.json"], strict=True):
                image, other = row["files"]
                samples = ROOT / "mmev/playground/samples"
                assert json.loads((tmp_path / other).read_text()) == json.loads(
                    (samples / record).read_text()
                )
                assert image == mixed[0]["files"][0]


def test_score_validation_and_cluster_pairing(tmp_path):
    from zero_shot import report, summarize

    trial = dict(
        source="test",
        id="1",
        group="g",
        question="q",
        target=[0, 1],
        direct=[0.8, 0.2],
        balanced=[0.3, 0.7],
    )
    opposite = {**trial, "target": [1, 0]}
    result = summarize([trial, opposite], ["A", "B"])
    assert result["fixed"] == result["broken"] == result["groups"] == 1
    assert result["delta_ci95"] == [0, 0]
    for bad in ([-1, 2], [1, 1], [1], [float("nan"), 0]):
        with pytest.raises(ValueError, match="distribution"):
            summarize([{**trial, "direct": bad}], ["A", "B"])
    row = dict(
        source="test",
        id="1",
        group_id="g",
        questions={"q": dict(criteria={"B": None, "A": None}, label="B")},
    )
    folder = tmp_path / "test"
    folder.mkdir()
    (folder / "rows.json").write_text(json.dumps([row]))
    for item in (opposite, {**trial, "group": "wrong"}, {**trial, "id": "2"}):
        (folder / "scores.jsonl").write_text(json.dumps(item))
        with pytest.raises(ValueError, match="mismatch"):
            report(tmp_path, tmp_path / "out.json", ["test"])


def test_format_comparison_requires_matching_questions_and_labels():
    from zero_shot import compare_views

    first = dict(id="a", source="chart", target=[1, 0], question="match", group="g", direct=[0, 1])
    second = {**first, "source": "text", "direct": [1, 0]}
    result = compare_views([first], [second])
    assert (result["fixed"], result["broken"]) == (1, 0)
    for key, value in [("id", "b"), ("group", "h"), ("target", [0, 1]), ("question", "other")]:
        with pytest.raises(ValueError, match="Unmatched"):
            compare_views([first], [{**second, key: value}])
