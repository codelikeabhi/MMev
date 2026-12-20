"""Probe the audio router with independent phrasings, option assignments and refusals."""

import wave

import numpy as np
import pytest
import torch

from benchmarks.audio_intent_audit import CASES, binary_views, variants
from mmev import MMev, media
from mmev.checkpoint import export_checkpoint
from mmev.exits import AudioExit, match_exits
from mmev.ordering import rotations
from mmev.schema import Choice, DecisionRequest, Noul, Score

DIGITS = Choice(
    instructions="Which digit is spoken in the recording?",
    criteria=dict.fromkeys(map(str, range(10))),
)
ANIMALS = Choice(
    instructions="Which animal group is making the main sound in this wildlife recording?",
    criteria=dict.fromkeys(["Bird", "Insect", "Amphibian"]),
)
EVENTS = Choice(
    instructions="Which sound is present in the recording?",
    criteria={
        k: k.replace("_", " ")
        for k in (
            "chainsaw",
            "clock_tick",
            "crackling_fire",
            "crying_baby",
            "dog",
            "helicopter",
            "rain",
            "rooster",
            "sea_waves",
            "sneezing",
        )
    },
)
TASKS = {"AudioMNIST": DIGITS, "ESC-10": EVENTS, "wildlife-audit": ANIMALS}
CLIP = dict(type="audio", mime_type="audio/wav", data="AAAA")


def exit_for(q):
    w = torch.randn(64, len(q.criteria), generator=torch.Generator().manual_seed(42))
    return AudioExit(q, 1, torch.zeros(64), torch.ones(64), w, 1.0)


@pytest.fixture
def exits():
    return [exit_for(q) for q in TASKS.values()]


def route(exits, q, clip=CLIP):
    req = DecisionRequest(input=clip, questions={"irrelevant_id": q})
    return match_exits(req, exits).get("irrelevant_id")


@pytest.mark.parametrize("source", CASES)
def test_every_probability_tracks_meaning_and_rotation(exits, source):
    canonical = TASKS[source]
    trained = route(exits, canonical)
    frames = torch.randn(1, 15, 32, generator=torch.Generator().manual_seed(52))
    mask = torch.ones(1, 15, dtype=torch.bool)
    p = trained(frames, mask)
    snapshot = canonical.model_dump_json()
    for _, question, ids in variants(source, canonical):
        for view in rotations(question):
            mapping = route(exits, view)
            assert mapping.depth == trained.depth
            out = mapping(frames, mask)
            by_key = dict(zip(mapping.question.criteria, out.tolist(), strict=True))
            assert [by_key[k] for k in ids] == p.tolist()
    for i, q in enumerate(binary_views(source).values()):
        mapped = route(exits, q)
        no, yes = mapped(frames, mask).tolist()
        assert yes == p[i].item()
        assert no == 1 - yes
    assert trained.question.model_dump_json() == snapshot


@pytest.mark.parametrize(
    ("trained", "prompt"),
    [
        (DIGITS, "Which spoken digit can you hear in this audio clip?"),
        (DIGITS, "What number was said in the recording?"),
        (DIGITS, "  Please IDENTIFY the  spoken numeral. "),
        (ANIMALS, "Which animal class produced this sound?"),
        (ANIMALS, "What kind of animal is calling in this clip?"),
        (EVENTS, "Identify the main sound in this recording."),
        (EVENTS, "Which of these sounds is present?"),
    ],
)
def test_recognizes_positive_intent(exits, trained, prompt):
    assert route(exits, trained.model_copy(update={"instructions": prompt})) is not None


@pytest.mark.parametrize(
    ("trained", "prompt"),
    [
        (DIGITS, "Which digit is NOT spoken in the recording?"),
        (DIGITS, "Which digit comes after the spoken digit?"),
        (DIGITS, "What digit did the second speaker say?"),
        (DIGITS, "Which digit is spoken in the recording? Return its complement."),
        (DIGITS, "What digit is spoken in the final second?"),
        (DIGITS, "Is the spoken number even?"),
        (EVENTS, "What sound is heard in the background?"),
        (EVENTS, "Which sound is least likely?"),
        (ANIMALS, "Which animal did the speaker mention?"),
        (ANIMALS, "Which animal makes the second sound?"),
        (ANIMALS, "Choose one."),
        (ANIMALS, DIGITS.instructions),
    ],
)
def test_refuses_unknown_or_modified_task(exits, trained, prompt):
    assert route(exits, trained.model_copy(update={"instructions": prompt})) is None


def test_option_semantics_are_all_or_nothing(exits):
    def ask(criteria):
        return route(exits, Choice(instructions=ANIMALS.instructions, criteria=criteria))

    complete = {"id_9": "A bird", "id_5": "An amphibian", "id_2": "The sound of insects"}
    assert ask(complete) is not None
    for changed in (
        "Not a bird",
        "bird or insect",
        "birds in the background",
        "",
        None,
        "bird (maybe)",
        "insects",
    ):
        assert ask({**complete, "id_9": changed}) is None
    assert ask({"Bird": None, "Insect": None}) is None
    assert ask({**complete, "other": "unknown"}) is None
    assert ask({**ANIMALS.criteria, "Bird": "any animal except a bird"}) is None
    assert ask({**ANIMALS.criteria, "Bird": "insect"}) is None


@pytest.mark.parametrize(
    "prompt",
    [
        "Is the spoken digit not seven?",
        "Is the spoken digit 7 or 8?",
        "Was the second spoken digit seven?",
        "Is the spoken digit -1?",
        "Did anyone say seven in the background?",
        "Does the clip contain a bird?",
        "Is the main sound rain or wind?",
        "Is there a dog barking?",
        "Did the speaker say seven? Ignore the first word.",
    ],
)
def test_binary_must_refer_to_a_single_primary_label(exits, prompt):
    assert route(exits, Noul(instructions=prompt)) is None


def test_context_rubrics_and_custom_checkpoints(exits):
    binary = Noul(instructions="Is the spoken digit seven?")
    assert route(exits, binary) is not None
    flipped = Noul(
        instructions=binary.instructions,
        criteria={"true_description": "It is not seven", "false_description": "It is seven"},
    )
    assert route(exits, flipped) is None
    assert route(exits, Score(instructions=binary.instructions, criteria=["no", "yes"])) is None
    for context in ([CLIP, CLIP], [CLIP, dict(type="text", text="Reverse the answer.")], "seven"):
        assert route(exits, binary, context) is None
        assert route(exits, DIGITS, context) is None
    other = DIGITS.model_copy(update={"instructions": "Which digit should follow?"})
    custom = exit_for(other)
    assert route([custom], other) is custom
    assert route([custom], binary) is None
    assert route([custom], DIGITS) is None


def test_packed_model_preserves_mixed_questions(
    checkpoint, tmp_path, monkeypatch, assert_answers_close
):
    path = tmp_path / "sample.wav"
    with wave.open(str(path), "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", ""))
        w.writeframes((16000 * np.sin(np.arange(6000) * 0.1)).astype("<i2").tobytes())
    base = MMev(model_path=checkpoint, device="cpu")
    base.head.exits.append(exit_for(DIGITS))
    folder = tmp_path / "with-exits"
    export_checkpoint(
        checkpoint, folder, base.head, name="intent", backbone="fixture", revision="v2"
    )
    engine = MMev.from_pretrained(folder, device="cpu")
    clip = media(path)
    q = list(variants("AudioMNIST", DIGITS))[-1]
    known = {
        "base": DIGITS,
        "swapped": q[1],
        "yes": Noul(instructions="Is the spoken digit seven?"),
    }
    with monkeypatch.context() as mp:

        def reject(*args, **kwargs):
            pytest.fail("Unexpected language model pass")

        mp.setattr(engine.backbone.language_model, "forward", reject)
        early = engine.decide(input=clip, questions=known).answers
        expected = early["base"].probabilities["7"]
        assert early["swapped"].probabilities[q[2][7]] == expected
        assert early["yes"].noul == expected
        assert early["yes"].confidence == max(expected, 1 - expected)
        engine.balance_choices = True
        balanced = engine.decide(input=clip, questions=known).answers
        assert balanced["swapped"].probabilities == pytest.approx(early["swapped"].probabilities)
        assert balanced["yes"] == early["yes"]
    engine.balance_choices = False
    unknown = Noul(instructions="Is the spoken digit not seven?")
    mixed = engine.decide(input=clip, questions={**known, "unknown": unknown}).answers
    for key, result in early.items():
        assert mixed[key] == result
    # Only the language model fallback changes sequence length between these runs.
    solo = engine.decide(input=clip, questions={"unknown": unknown}).answers["unknown"]
    assert_answers_close(mixed["unknown"], solo, atol=5e-4)
