"""Offline checks against the classifiers and data frozen before wildlife inference."""

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/wildlife"
REPORT = json.loads((RESULTS / "report.json").read_bytes())


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import wildlife_groups

    return wildlife_groups


def test_evaluated_fits_match_pre_inference_commit(study):
    # Both hashes are from 406e8ed, which contains no holdout scores.
    raw = (RESULTS / "training.json").read_bytes()
    training = json.loads(raw)
    assert hashlib.sha256(raw).hexdigest() == (
        "cb9b993d30523d2345914f1a0584b0822b0cbbc2cc32fc1b999a1de2ec1cffba"
    )
    assert training == {k: REPORT[k] for k in training}
    assert training["taxonomy_sha256"] == study.TAXONOMY_SHA
    assert training["labels_sha256"] == study.LABELS_SHA
    assert set(training["fits"]) == set(study.METHODS)
    assert len({fit["selected"]["head_sha256"] for fit in training["fits"].values()}) == 4
    panel = study.wildlife_holdout
    assert (
        REPORT["holdout_sha256"]
        == panel.SHA256
        == ("52fb11b8e5abb69f35b93d2a513bf34a309de8e9aefe6d20b39e2829ef199c49")
    )
    manifest = panel._locked(panel)
    panel._verify_split(manifest)
    assert {row["observation"] for row in manifest["Bird"]} >= {404950850}


@pytest.mark.parametrize(
    "name, correct, brier, accepted, errors",
    [
        ("embedding42", 103, 0.4659375725, 68, 9),
        ("grouped42", 127, 0.2148423705, 99, 4),
        ("embedding222", 116, 0.3112652949, 27, 0),
        ("grouped222", 131, 0.2059205901, 82, 1),
    ],
)
def test_counts_and_accuracy_intervals(study, name, correct, brier, accepted, errors):
    row = REPORT["test"]["methods"][name]
    assert row["questions"] == 150
    assert row["correct"] == correct
    assert row["accuracy"] == pytest.approx(correct / 150)
    assert row["brier"] == pytest.approx(brier)
    assert (row["accepted_at_90"], row["accepted_errors"]) == (accepted, errors)
    matrix = row["confusion"]
    assert matrix.keys() == study.CLASSES.keys()
    assert all(c.keys() == matrix.keys() and sum(c.values()) == 50 for c in matrix.values())
    assert sum(matrix[k][k] for k in matrix) == correct
    observers = {i: [int(i < correct)] for i in range(150)}
    assert row["ci95"] == pytest.approx(study.grouped_interval(observers))


@pytest.mark.parametrize(
    "name, fixed, broken, exact_p",
    [
        ("embedding222", 21, 6, 0.005924612283706665),
        ("embedding42", 37, 9, 0.000040560361327379724),
        ("grouped42", 4, 0, 0.125),
    ],
)
def test_paired_accuracy_and_exact_test(study, name, fixed, broken, exact_p):
    test = REPORT["test"]
    other = test["methods"][name]
    main = test["methods"]["grouped222"]
    pair = test["grouped222_minus"][name]
    assert (pair["fixed"], pair["broken"]) == (fixed, broken)
    assert other["correct"] + fixed - broken == main["correct"]
    n = fixed + broken
    changes = [1] * fixed + [-1] * broken + [0] * (150 - n)
    interval = study.grouped_interval({i: [v] for i, v in enumerate(changes)})
    assert pair["delta_ci95"] == pytest.approx(interval)
    p = 2 * sum(math.comb(n, k) for k in range(min(fixed, broken) + 1)) / 2**n
    assert p == pytest.approx(exact_p)
    low, high = pair["brier_delta_ci95"]
    assert low < main["brier"] - other["brier"] < high
    if name == "embedding222":
        assert [low, high] == pytest.approx([-0.1701403331, -0.0394935799])


def test_wildlife_chart_matches_report(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "benchmarks"))
    import wildlife_chart

    svg = wildlife_chart.render(REPORT)
    assert svg == (RESULTS / "accuracy.svg").read_text(encoding="utf-8")
    root = ET.fromstring(svg)
    assert root.attrib["aria-labelledby"] == "title desc"
    assert root.findtext("{*}title") and root.findtext("{*}desc")
    labels = [node.text for node in root.findall(".//{*}text")]
    for method in REPORT["test"]["methods"].values():
        assert f"{method['accuracy']:.1%}" in labels
        assert f"{method['correct']} / 150" in labels
        assert f"{method['brier']:.3f}" in labels
    assert "+10.0 percentage points" in labels
    assert "21 errors corrected, 6 new errors" in labels
    assert {"+16 pts", "+10 pts", "+4 pts"} <= set(labels)
