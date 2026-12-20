from copy import deepcopy

import pytest
import torch
from PIL import Image

from mmev import Choice, DecisionRequest, MMev, media
from mmev.checkpoint import export_checkpoint
from mmev.vision import VisionProbe, fingerprint, match_probes, pool, read_probes


def probe(question, width=64):
    return VisionProbe(
        torch.tensor([list(fingerprint("image", question))], dtype=torch.uint8),
        torch.zeros(width),
        torch.ones(width),
        torch.randn(width, 2),
        torch.tensor(4.0),
        torch.tensor(1.1),
    )


def test_visual_pool():
    tokens = torch.tensor([[1.0, 4.0], [3.0, 2.0]])
    assert pool(tokens).tolist() == [2.0, 3.0, 1.0, 1.0]
    assert pool(tokens[:1]).tolist() == [1.0, 4.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        pool(tokens[:0])


@pytest.mark.parametrize("width", [64, 96])
def test_probe_round_trip(checkpoint, tmp_path, width, assert_answers_close):
    model = MMev(model_path=checkpoint, device="cpu")
    path = tmp_path / "file.png"
    Image.new("RGB", (32, 32), "red").save(path)
    q = Choice(instructions="Color?", criteria={"red": None, "blue": None})
    other = q.model_copy(update={"instructions": "Which color is absent?"})
    req = DecisionRequest(input=media(path), questions={"first": q, "other": other})
    baseline = model.predict(req)
    route = probe(q, width)
    model.head.probes.append(route)
    assert match_probes(req, [route]) == {"first": route}
    assert not match_probes(
        DecisionRequest(input=[*req.blocks, *req.blocks], questions={"first": q}), [route]
    )
    assert not match_probes(
        req.model_copy(
            update={
                "questions": {
                    "q": q.model_copy(update={"criteria": {"red": "blue", "blue": "red"}})
                }
            }
        ),
        [route],
    )
    candidate = model.predict(req)
    assert candidate.answers["first"] != baseline.answers["first"]
    assert candidate.answers["other"] == baseline.answers["other"]
    solo = model.decide(input=media(path), questions={"sole": q})
    assert_answers_close(solo.answers["sole"], candidate.answers["first"], atol=1e-4)
    folder = tmp_path / "vision"
    bundle = export_checkpoint(
        checkpoint, folder, model.head, name="probe", backbone="tiny", revision="v1"
    )
    assert bundle.format == "mmev-packed-v3"
    loaded = MMev.from_pretrained(folder, device="cpu")
    assert loaded.predict(req).answers == candidate.answers
    assert loaded.info()["head_sha256"] == model.info()["head_sha256"]


def test_reject_invalid_probe():
    q = Choice(instructions="Color?", criteria={"red": None, "blue": None})
    original = probe(q)
    state = {"probes.0." + k: v for k, v in original.state_dict().items()}
    assert read_probes(state)[0].keys == original.keys
    extra = {"probes.1." + k: v for k, v in original.state_dict().items()}
    with pytest.raises(ValueError, match="Overlapping"):
        read_probes(state | extra)
    with pytest.raises(ValueError, match="indices"):
        read_probes(extra)
    for key in ("scale", "center", "weight", "temperature", "strength"):
        damaged = deepcopy(state)
        damaged["probes.0." + key].fill_(float("nan"))
        with pytest.raises(ValueError, match="Invalid vision probe"):
            read_probes(damaged)


def test_training_features_match_inference(model, tmp_path, monkeypatch):
    from pathlib import Path

    from mmev.evaluation import labeled

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "benchmarks"))
    from flagship_data import Item

    from benchmarks.flagship_v3 import extract

    path = tmp_path / "test.png"
    Image.new("RGB", (32, 32), "red").save(path)
    row = labeled(
        dict(
            input=media(path),
            questions={
                "classify": dict(
                    type="choice",
                    instructions="Color?",
                    criteria={"red": None, "blue": None},
                    label="red",
                )
            },
        )
    )
    vision, unused = extract(model, Item("train", "fixture", "same", row))
    actual, questions = extract(model, Item("dev", "fixture", "same", row))
    assert unused is None
    torch.testing.assert_close(actual, vision)
    torch.testing.assert_close(questions, model.encode(row.request)[0])


def test_balanced_choices_never_apply_one_asymmetric_probe(checkpoint, tmp_path):
    model = MMev(model_path=checkpoint, device="cpu", balance_choices=True)
    path = tmp_path / "color.png"
    Image.new("RGB", (24, 32), "blue").save(path)
    q = Choice(instructions="Color?", criteria={"blue": None, "red": None})
    req = DecisionRequest(input=media(path), questions={"q": q})
    original = model.predict(req)
    model.head.probes.append(probe(q))
    assert model.predict(req) == original


def test_question_features_even_when_widths_match():
    q = Choice(instructions="Which?", criteria={"x": None, "y": None})
    head = VisionProbe(
        torch.tensor([list(fingerprint("document", q))], dtype=torch.uint8),
        torch.zeros(2),
        torch.ones(2),
        torch.eye(2),
        torch.tensor(1.0),
        torch.tensor(1.0),
        question_only=torch.tensor(True),
    )
    state = {"probes.0." + k: v for k, v in head.state_dict().items()}
    recovered = read_probes(state)[0]
    result = recovered(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0]), torch.zeros(2))
    assert result.argmax() == 1
    for invalid in (torch.tensor(1), torch.tensor([True]), torch.tensor(False)):
        state["probes.0.question_only"] = invalid
        with pytest.raises(ValueError, match="question feature"):
            read_probes(state)
