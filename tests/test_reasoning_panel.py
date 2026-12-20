"""Offline fixtures for the held-out reasoning panel."""

import json

import pytest

from benchmarks import reasoning_panel as panel


def test_aqua_drops_rationales_and_preserves_original_choices():
    row = {
        "question": "How many?",
        "options": ["A) 14", "B)23", "C)None", "D)Something else", "E)0"],
        "correct": "B",
        "rationale": "Never expose this.",
    }
    parsed = panel.parse("aqua", json.dumps(row).encode())
    [(source, _, example)] = panel.select("aqua", parsed, 1)
    assert source == "aqua"
    assert example.request.input == row["question"]
    assert example.request.questions["q"].criteria == {
        "A": "14",
        "B": "23",
        "C": "None",
        "D": "Something else",
        "E": "0",
    }
    assert example.targets["q"] == [0, 1, 0, 0, 0]
    row["correct"] = "D"
    row["rationale"] = "A different explanation."
    [(source, _, alternative)] = panel.select(
        "aqua", panel.parse("aqua", json.dumps(row).encode()), 1
    )
    assert alternative.request == example.request
    assert alternative.targets["q"] == [0, 0, 0, 1, 0]


def test_logiqa_rejects_ambiguous_or_incomplete_records():
    data = b"\nd\nContext\nWhat follows?\nA.red\nB.blue\nC.gray\nD.gold\n"
    reordered = data.replace(b"B.blue\nC.gray", b"C.gray\nB.blue")
    assert list(panel.parse("logiqa", reordered + data)) == [
        ("Context", "What follows?", ["red", "blue", "gray", "gold"], "D")
    ]
    with pytest.raises(ValueError, match="Incomplete"):
        list(panel.parse("logiqa", data + b"\n"))


def test_arc_limits_to_original_four_lettered_answers(monkeypatch):
    valid = {
        "question": "What?",
        "choices": {"text": ["a", "b", "c", "d"], "label": list("ABCD")},
        "answerKey": "C",
    }
    numeric = {**valid, "choices": {"text": ["a", "b", "c", "d"], "label": list("1234")}}
    monkeypatch.setattr(panel, "arc_rows", lambda _: [valid, numeric])
    assert list(panel.parse("arc", b"")) == [("What?", panel.PROMPT, ["a", "b", "c", "d"], "C")]


def test_selection_is_blind_to_key_and_duplicate_evidence():
    rows = [(f"Context {i}", "Pick.", ["x", "y", "z", "w"], "B") for i in range(5)]
    alt = [(s, q, options, "D") for s, q, options, _ in reversed(rows)]
    extra = [
        (" CONTEXT   0 ", "Other.", ["y", "z", "a", "b"], "A"),
        ("Unknown", "Pick.", ["xy", "XY", "x", "b"], "D"),
    ]
    selected = list(panel.select("source", rows + extra, 3))
    assert [g for _, g, _ in selected] == [g for _, g, _ in panel.select("source", alt, 3)]
    with pytest.raises(ValueError, match="Not enough"):
        list(panel.select("source", rows + extra, 6))


def test_cached_source_digest_checked_before_parsing(tmp_path):
    folder = tmp_path / "reasoning"
    folder.mkdir()
    (folder / "aqua.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Unexpected data"):
        next(panel.cases(tmp_path))
