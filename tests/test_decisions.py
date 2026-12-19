import json
import math

import pytest
import torch
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mmev import Choice, DecisionRequest, MMev, Noul, Score
from mmev.benchmarks import _jev
from mmev.evaluation import dataset, evaluate, labeled, metrics
from mmev.model import answer
from mmev.packing import MAX_TOKENS, layout
from mmev.server import create_app
from mmev.training import fit, fit_temperature

QUESTIONS = {
    "color": Choice(instructions="What color?", criteria={"red": "", "blue": ""}),
    "check": Noul(instructions="Is it blue?"),
    "quality": Score(instructions="What quality?", criteria=["bad", "fair", "good"]),
}


def test_mask_and_position_reset():
    pos, masks, ends = layout(3, [2, 3], window=2)
    assert pos.tolist() == [[0, 1, 2, 3, 4, 3, 4, 5]]
    assert ends.tolist() == [4, 7]
    full = masks["full_attention"][0, 0]
    assert full[5].tolist() == [True, True, True, False, False, True, False, False]
    assert not full[:3, 3:].any()
    assert not full[3:5, 5:].any()
    assert not full[5:, 3:5].any()
    assert masks["sliding_attention"][0, 0, 5].nonzero().flatten().tolist() == [2, 5]
    with pytest.raises(ValueError):
        layout(MAX_TOKENS, [1], 12)


def test_packed_forward_matches_independent_questions(model, assert_answers_close):
    calls = []
    hook = model.backbone.register_forward_hook(lambda *args: calls.append(1))
    result = model.decide(input="red", questions=QUESTIONS)
    hook.remove()
    assert calls == [1]
    total = 0
    for name, question in QUESTIONS.items():
        single = model.decide(input="red", questions={"other_key": question})
        total += single.usage.total_tokens
        assert_answers_close(single.answers["other_key"], result.answers[name], atol=5e-4)
    assert result.usage.total_tokens < total
    assert result.usage.total_output_tokens == 0


def test_typed_answers():
    choice = answer(QUESTIONS["color"], [0.5, 0.5])
    assert choice.choice == "blue"
    assert answer(QUESTIONS["check"], [0.8, 0.2]).confidence == 0.8
    score = answer(QUESTIONS["quality"], [0.1, 0.4, 0.5])
    assert score.score == pytest.approx(1.4)
    assert score.legend["1"] == "fair"
    assert score.confidence == 0.5


@pytest.mark.parametrize(
    "data",
    [
        {"input": "  "},
        {"input": []},
        {"questions": {}},
        {"questions": {"a/b": QUESTIONS["check"]}},
        {"input": {"type": "image", "uri": "file:///private", "mime_type": "image/png"}},
        {"questions": {"a": {"type": "choice", "instructions": "?", "criteria": {"one": ""}}}},
        {"questions": {"a": {"type": "score", "instructions": "?", "criteria": ["", "ok"]}}},
        {"questions": {"a": {"type": "noul", "instructions": "?", "label": True}}},
    ],
)
def test_invalid_requests(data):
    with pytest.raises(ValidationError):
        DecisionRequest.model_validate({"input": "red", "questions": QUESTIONS, **data})


def test_api(model):
    client = TestClient(create_app(model))
    assert client.get("/health").status_code == 200
    payload = {"state": {"color": "blue"}, "questions": {"x": QUESTIONS["check"].model_dump()}}
    for path in ["/v1/systemone", "/v1/decisions", "/v1beta/decisions"]:
        response = client.post(path, json=payload)
        assert response.status_code == 200
        assert 0 <= response.json()["answers"]["x"]["noul"] <= 1
    response = client.post("/v1/decisions", json={"input": "private", "questions": {}})
    assert response.status_code == 422 and "private" not in response.text


def test_dataset_and_metrics():
    row = {
        "state": "red",
        "questions": {"x": {"type": "noul", "instructions": "red?", "src": "foo", "label": True}},
    }
    example = labeled(row)
    assert example.targets == {"x": [0, 1]}
    assert "label" not in example.request.model_dump_json()
    assert "foo" not in example.request.model_dump_json()
    row["questions"]["x"]["label"] = 1
    with pytest.raises(ValueError):
        labeled(row)
    m = metrics([([0.1, 0.9], [0, 1]), ([0.75, 0.25], [0, 1])])
    assert m["accuracy"] == 0.5
    assert m["brier"] == pytest.approx((0.02 + 1.125) / 2)
    assert m["ece"] == pytest.approx(0.425)
    assert m["nll"] == pytest.approx(-math.log(0.9 * 0.25) / 2)
    q = _jev(
        {
            "state": "red",
            "question": {
                "type": "noul",
                "instructions": "blue?",
                "criteria": {"true": "blue", "false": "other"},
            },
            "expected": "no",
        }
    )
    assert q.targets["q"] == [1, 0]


def test_temperature_handles_masked_options():
    logits = torch.tensor([[5.0, 0.0, -torch.inf], [5.0, 0.0, -torch.inf], [0.0, 1.0, 2.0]])
    labels = torch.tensor([0, 1, 2])
    t = fit_temperature(logits, labels)
    loss = torch.nn.functional.cross_entropy
    assert t > 1 and loss(logits / t, labels) < loss(logits, labels)


def test_fit_and_reload(tmp_path, checkpoint):
    train, calib, head = [tmp_path / n for n in ("train.jsonl", "calib.jsonl", "head.safetensors")]
    for path, text in [(train, "red"), (calib, "blue")]:
        row = DecisionRequest(input=text, questions=QUESTIONS).model_dump()
        for name, label in zip(QUESTIONS, [text, text == "blue", 1], strict=True):
            row["questions"][name]["label"] = label
        path.write_text(json.dumps(row))
    model = MMev(model_path=checkpoint, device="cpu")
    before = model.head.weight.detach().clone()
    with pytest.raises(ValueError):
        fit(model, train, train, head)
    report = fit(model, train, calib, head)
    assert report["train_questions"] == 3
    assert not torch.equal(before, model.head.weight)
    other = MMev(model_path=checkpoint, device="cpu", head=head)
    assert model.decide(input="red", questions=QUESTIONS) == other.decide(
        input="red", questions=QUESTIONS
    )
    assert evaluate(other, dataset(calib))["questions"] == 3


def test_chunked_attention_keeps_global_context():
    from types import SimpleNamespace

    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    from mmev.model import _chunked_attention

    module = SimpleNamespace(num_key_value_groups=1)
    q, k, v = torch.randn(3, 1, 1, 1033, 8)
    _, masks, _ = layout(999, [18, 16], 12)
    for mask in masks.values():
        reference, _ = sdpa_attention_forward(module, q, k, v, mask)
        actual, _ = _chunked_attention(module, q, k, v, mask)
        torch.testing.assert_close(actual, reference)
