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
        reports = [load(engine + "-" + suffix) for engine in ("gemma", "qwen")]
        svg = chart.draw(refs, *reports, split)
        assert svg == (directory / (split + ".svg")).read_text()
        assert (">Jev</text>" in svg) == (split == "development")
    with pytest.raises(ValueError, match="split"):
        chart.draw(refs, load("gemma-dev"), load("qwen-test"), "test")
