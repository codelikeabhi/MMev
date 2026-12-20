"""Check the paired comparison without downloads or API credentials."""

import hashlib
import json
from unittest.mock import Mock

import pytest

from benchmarks import competitors as c


def example(key="case-a"):
    return {
        "id": key,
        "family": "policy",
        "state": {"record": "A"},
        "question": {
            "type": "noul",
            "instructions": "Is this A?",
            "criteria": {"true": "A", "false": "Other"},
        },
        "labels": ["no", "yes"],
        "expected": "yes",
        "group": "pair",
        "provenance": {"rationale": "private rationale"},
    }


def test_matched_groups_and_provider_coverage():
    rows = [example(), example("case-b"), {**example("case-c"), "group": None}]
    ours = {"case-a": 1, "case-b": 0, "case-c": 0}
    other = {"case-c": 1, "case-b": 1, "case-a": 0}
    report = c.summarize({"original": rows}, ours, {"other": other})["public"]
    assert report["questions"] == 3 and report["groups"] == 2
    delta = report["comparisons"]["other"]
    assert (delta["mmev_only_correct"], delta["other_only_correct"]) == (1, 2)
    assert delta["accuracy_difference"] == pytest.approx(-1 / 3)
    assert delta["difference_ci95"] == [-1, 0]
    with pytest.raises(ValueError, match="exactly one"):
        c.summarize({"original": rows}, ours, {"other": {"case-a": 1}})
    with pytest.raises(ValueError, match="exactly one"):
        c.summarize({"original": rows + [rows[0]]}, ours, {"other": other})


def test_local_kev_strips_labels_and_rejects_truncation(monkeypatch):
    row = example()
    card = {
        "models": [
            {
                "run": "adapter",
                "base": "base",
                "backend": "mlx",
                "dtype": "bf16",
                "temperature": 1,
                "truncate_states": False,
            }
        ]
    }
    result = {"model": "kev-latest", "answers": {"q": {"type": "noul", "noul": 0.9}}}
    fetch = Mock(side_effect=[card, result, card])
    monkeypatch.setattr(c, "kev_request", fetch)
    scores, _ = c.local_kev([row], 8724)
    assert scores == {"case-a": 1}
    assert fetch.call_args_list[1].args == (
        8724,
        "/v1/systemone",
        {"model": "kev-latest", "state": row["state"], "questions": {"q": row["question"]}},
    )
    fetch.side_effect = [card, {**result, "truncated": True}]
    with pytest.raises(ValueError, match="truncated"):
        c.local_kev([row], 8724)


def test_local_kev_ordinal_uses_mode_and_validates_options(monkeypatch):
    answer = {"type": "score", "score": 1.1, "probabilities": {"0": 0.35, "1": 0.2, "2": 0.45}}
    row = {**example(), "question": {"type": "score"}, "labels": ["0", "1", "2"], "expected": 2}
    result = {"answers": {"q": answer}, "model": "kev-latest"}
    card = {
        "models": [
            {
                "run": "adapter",
                "base": "base",
                "backend": "mlx",
                "dtype": "bf16",
                "temperature": 1,
                "truncate_states": False,
            }
        ]
    }
    monkeypatch.setattr(c, "kev_request", Mock(side_effect=[card, result, card]))
    correct, _ = c.local_kev([row], 8724)
    assert correct[row["id"]] == 1
    for p in [{"0": 1}, {"0": 0.5, "1": 0.3, "2": 0.4}, {"0": float("nan"), "1": 0, "2": 0}]:
        with pytest.raises(ValueError, match="Invalid probabilities"):
            c.winner(row, p)


def test_published_kev_alignment_and_totals():
    r = example()
    pred = {
        "task_id": r["id"],
        "ok": True,
        "valid": True,
        "predicted": "yes",
        "correct": True,
        "probs": {"yes": 0.9, "no": 0.1},
    }
    digest = hashlib.sha256((json.dumps(r, sort_keys=True) + "\n").encode()).hexdigest()
    summary = {"dataset_hash": digest, "n_valid": 1, "n_correct": 1, "complete": True}
    assert c.kev_reference([r], [pred], summary) == {"case-a": 1}
    with pytest.raises(ValueError, match="dataset"):
        c.kev_reference([{**r, "state": "changed"}], [pred], summary)
    with pytest.raises(ValueError, match="Duplicate"):
        c.kev_reference([r], [pred, pred], summary)
    with pytest.raises(ValueError, match="Inconsistent"):
        c.kev_reference([r], [{**pred, "correct": False}], summary)


def test_jev_does_not_count_missing_or_failed_items_as_wrong():
    task = {"id": "case-a", "public": True, "topic": "policy", "type": "noul"}
    system = {"partial": False, "public_tasks": {"case-a": ["c", 0.45]}}
    artifact = {"tasks": [task], "systems": {c.JEV_MODEL: system}}
    assert c.jev_reference([example()], artifact) == {"case-a": 1}
    system["public_tasks"]["case-a"][0] = "f"
    with pytest.raises(ValueError, match="did not complete"):
        c.jev_reference([example()], artifact)


def test_compare_requires_published_jev_and_google(monkeypatch):
    monkeypatch.setattr(c, "google_reference", lambda _: {"model": "Google"})
    monkeypatch.setattr(c, "references", lambda *_: {c.JEV_MODEL: {"case-a": 1}})
    run = {
        "provider": "mmev",
        "identity": {},
        "completed_utc": "t",
        "datasets": c.DATASETS,
        "correct": {"case-a": 0},
    }
    report = c.compare(None, {"hard": [example()]}, [run])
    assert report["published_only"] == ["jev", "google"]
    assert report["hard_by_family"]["policy"]["correct"] == {"mmev": 0, c.JEV_MODEL: 1}
    with pytest.raises(ValueError, match="repeated"):
        c.compare(None, {"hard": [example()]}, [run, run])
    with pytest.raises(ValueError, match="Dataset"):
        c.compare(None, {"hard": [example()]}, [{**run, "datasets": {"hard": "other"}}])
    for provider in ("jev", "google"):
        with pytest.raises(ValueError, match="Unknown"):
            c.compare(None, {"hard": [example()]}, [run, {**run, "provider": provider}])
