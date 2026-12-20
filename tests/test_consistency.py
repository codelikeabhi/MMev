from pathlib import Path

import pytest
import torch

from mmev import DecisionRequest
from mmev.evaluation import labeled
from mmev.model import answer
from mmev.schema import Result


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    import consistency

    return consistency


def test_paired_group_reporting(harness):
    rows = [
        (
            "pdf-agnews",
            str(i),
            labeled(
                dict(
                    input=f"story {i}",
                    questions={
                        "topic": dict(
                            type="choice",
                            instructions="Topic",
                            criteria={"A": None, "B": None},
                            label="B",
                        ),
                        "is_sport": dict(type="noul", instructions="Sport?", label=False),
                    },
                )
            ),
        )
        for i in range(4)
    ]

    def predict(request):
        assert isinstance(request, DecisionRequest)
        return tuple(
            Result(
                model="mmev",
                usage=None,
                answers={name: answer(q, p) for name, q in request.questions.items()},
            )
            for p in ([0.75, 0.25], [0.25, 0.75])
        )

    report = harness.compare(rows, predict, {"all": ["pdf-agnews"]})
    assert report["all"]["groups"] == 4
    assert report["all"]["fixed"] == report["all"]["regressed"] == 4
    assert report["all"]["accuracy_change_95"] == [0.0, 0.0]
    assert report["news_breakdown"]["topic"]["fitted"]["correct"] == 4
    assert report["news_breakdown"]["binary"]["baseline"]["correct"] == 4
    with pytest.raises(ValueError, match="Repeated"):
        harness.compare(rows + rows, predict, {"all": ["pdf-agnews"]})
    with pytest.raises(ValueError, match="sources"):
        harness.compare(rows, predict, {"all": ["other"]})


def test_training_selection_uses_held_out_examples(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    from flagship_v4 import choose_projection, group_id

    labels = torch.arange(32) % 2
    train = torch.arange(32) < 16
    features = torch.nn.functional.one_hot(labels, 2).float()
    base = features[~train] * 4
    key = bytes(range(32))
    assert group_id("  Are we? ") == group_id("ARE WE")
    probe, stats = choose_projection(torch.zeros_like(features), features, labels, train, base, key)
    assert probe is None and stats["selected"] is None
    probe, stats = choose_projection(
        torch.zeros_like(features), features, labels, train, -base, key
    )
    assert probe is not None
    assert stats["selected"]["halves"] == [8, 8]
    assert probe.keys == {key}


def test_public_reports_compare_the_intended_models():
    import json

    from benchmarks.consistency_figure import chart

    folder = Path(__file__).resolve().parents[1] / "results" / "flagship-v4"

    def read(file):
        return json.loads((folder / (file + ".json")).read_bytes())

    base, full = read("documents")["heads"]
    core = read("confirmation")["heads"][1]
    assert len({base, full, core}) == 3
    assert read("confirmation")["heads"] == [base, core]
    assert read("media")["heads"] == read("previous")["heads"] == [base, full]
    assert read("selection")["head_sha256"] == full
    assert read("selection")["parent_head"] == base
    assert read("temperature")["head_sha256"] == core
    budget = read("temperature.budget")
    assert budget["head_sha256"] == core
    assert sum(budget["jevbench"]["correct"].values()) == budget["jevbench"]["metrics"]["correct"]
    assert all(row["actual_tokens"] <= 2 * row["direct_tokens"] for row in budget["usage"].values())
    for split in ("initial", "additional"):
        assert (
            budget["reasoning"][split]["ordered_request_sha256"]
            == read("temperature")[split]["ordered_request_sha256"]
        )
    assert read("reasoning")["head_sha256"] == read("jevbench")["head_sha256"] == full
    assert (
        read("reasoning")["ordered_request_sha256"]
        == read("temperature")["initial"]["ordered_request_sha256"]
    )
    for mode in ("direct", "reviewed"):
        pair = read("paired-" + mode)
        assert pair["live"]["mmev"]["identity"]["head_sha256"] == full
        assert pair["published_only"] == ["jev", "google"]
        assert (
            pair["accuracy"]["public"]["mmev_correct"]
            == read("jevbench")["metrics"][mode]["correct"]
        )
    assert (folder / "documents.svg").read_text(encoding="utf-8") == chart(folder)
