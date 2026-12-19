import wave

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from transformers import LlamaConfig, LlamaForCausalLM

from mmev import Choice, DecisionRequest, MMev, Noul, Score, media
from mmev.evaluation import evaluate, labeled
from mmev.packing import options
from mmev.server import create_app
from mmev.training import fit
from mmev.transformers_backend import _encode_prompt

QUESTIONS = {
    "q": Noul(instructions="Is it red?"),
    "color": Choice(instructions="Which color?", criteria={"red": "", "blue": ""}),
    "quality": Score(instructions="How good?", criteria=["bad", "fair", "good"]),
}


def llama():
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            max_position_embeddings=256,
            tie_word_embeddings=False,
        )
    ).eval()


def test_untied_head_matches_full_lm_and_counts_context(model, assert_answers_close):
    lm = llama()
    tok = model.processor.tokenizer
    lm.lm_head = torch.nn.Linear(32, 64, bias=True)
    engine = MMev.from_transformers(lm, tok, name="tiny")
    result = engine.decide(input="red", questions=QUESTIONS)
    total = 0
    for name, q in QUESTIONS.items():
        batch = _encode_prompt(tok, ["red"], q, False)
        total += batch["input_ids"].numel()
        codes = ["No", "Yes"] if name == "q" else list("ABC")[: len(q.criteria)]
        ids = tok.convert_tokens_to_ids(codes)
        expected = lm(**batch).logits[0, -1, ids].softmax(0)
        response = result.answers[name]
        if name == "q":
            assert response.noul == pytest.approx(expected[1].item(), abs=1e-6)
        else:
            assert list(response.probabilities.values()) == pytest.approx(
                expected.tolist(), abs=1e-6
            )
        single = engine.decide(input="red", questions={"alone": q})
        assert_answers_close(single.answers["alone"], response, atol=1e-6)
    assert result.usage.total_tokens == total
    assert engine.info()["modalities"] == ["text"]
    assert engine.info()["max_tokens"] == 256
    with pytest.raises(ValueError, match="256 tokens"):
        engine.decide(input="red " * 300, questions=QUESTIONS)


def test_auto_local_and_head_binding(model, tmp_path):
    path = tmp_path / "llama"
    llama().save_pretrained(path)
    model.processor.tokenizer.save_pretrained(path)
    engine = MMev(model_path=path, device="cpu", offline=True)
    assert engine.backend == "transformers"
    data = tmp_path / "test.jsonl"
    data.write_text(
        '{"input":"red","questions":{"q":{"type":"noul","instructions":"red?","label":true}}}\n'
    )
    head = tmp_path / "head.safetensors"
    fit(engine, None, data, head)
    reloaded = MMev(str(path), device="cpu", head=head)
    assert reloaded.head.temperature == engine.head.temperature
    with pytest.raises(ValueError, match="differ"):
        MMev.from_transformers(llama(), model.processor.tokenizer, name="llama", head=head)
    with pytest.raises(ValueError, match="Packed"):
        MMev(model_path=path, backend="gemma")
    with pytest.raises(ValueError, match="Revisions"):
        MMev(model_path=path, revision="main")


def test_portable_mixed_media(checkpoint, tmp_path):
    engine = MMev(model_path=checkpoint, backend="transformers", device="cpu")
    png = tmp_path / "test.png"
    Image.new("RGB", (100, 85), "red").save(png)
    wav = tmp_path / "test.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(16000)
        f.writeframes(bytes(32000))
    result = engine.decide(input=[media(png), media(wav)], questions={"q": QUESTIONS["q"]})
    counts = {c.modality: c.tokens for c in result.usage.input_tokens_by_modality}
    assert set(counts) == {"text", "audio", "image"}
    assert sum(counts.values()) == result.usage.total_tokens


def test_http_discovery_and_unsupported_inputs():
    def score(parts, q):
        assert parts == ["red"]
        return {k: float(i) for i, k in enumerate(options(q))}

    engine = MMev.from_scorer("local", score)
    client = TestClient(create_app(engine))
    assert client.get("/v1/models").json() == {"data": [engine.info()]}
    data = DecisionRequest(input="red", questions=QUESTIONS, model="local").model_dump()
    result = client.post("/v1/decisions", json=data).json()
    assert result["model"] == "local" and result["usage"] is None
    assert result["answers"]["color"]["choice"] == "red"
    assert result["answers"]["q"]["noul"] > 0.7
    assert result["answers"]["quality"]["score"] > 1.5
    assert client.post("/v1/decisions", json={**data, "model": "unloaded"}).status_code == 422
    image = {"type": "image", "mime_type": "image/png", "data": "abc"}
    response = client.post("/v1/decisions", json={**data, "input": image})
    assert response.status_code == 422 and "Unsupported input" in response.text
    ex = labeled(
        {"input": "red", "questions": {"q": {**QUESTIONS["q"].model_dump(), "label": True}}}
    )
    assert evaluate(engine, [ex])["input_tokens"] is None


@pytest.mark.parametrize(
    "logits",
    [
        {},
        {"false": 0, "true": 1, "extra": 0},
        {"false": 0, "true": float("nan")},
        {"false": float("inf"), "true": 1},
        {"false": 0, "true": "1"},
        {"false": 0, "true": True},
    ],
)
def test_bad_scorer(logits):
    engine = MMev.from_scorer("bad", lambda parts, q: logits)
    with pytest.raises(ValueError, match="logit"):
        engine.decide(input="red", questions={"q": QUESTIONS["q"]})


def test_binary_letter_fallback_and_missing_codes(model, monkeypatch):
    from mmev.model import DecisionHead
    from mmev.packing import prompt

    tok = model.processor.tokenizer
    normal = tok.encode

    def split_binary(text, **kwargs):
        return [1, 2] if text.strip() in ("Yes", "No") else normal(text, **kwargs)

    monkeypatch.setattr(tok, "encode", split_binary)
    engine = MMev.from_transformers(llama(), tok, name="letters")
    assert engine.head.binary_letters
    assert "A. No" in prompt(QUESTIONS["q"], binary_letters=True)
    assert torch.equal(engine.head.weight[:2], engine.head.weight[2:4])
    with pytest.raises(ValueError, match="Yes and No"):
        DecisionHead(torch.zeros(64, 32), tok, None, packed=True)
    monkeypatch.setattr(tok, "encode", lambda text, **k: [1, 2])
    with pytest.raises(ValueError, match="A-Z"):
        MMev.from_transformers(llama(), tok, name="unsupported")


def test_processor_cannot_silently_drop_image(model):
    from mmev.transformers_backend import _counts

    with pytest.raises(ValueError, match="verify image"):
        _counts(
            {"input_ids": torch.tensor([[4]]), "pixel_values": None},
            model.processor,
            model.backbone.config,
            [Image.new("RGB", (32, 32))],
        )


def test_head_identity_and_iterable_calibration(tmp_path, model):
    engine = MMev.from_transformers(llama(), model.processor.tokenizer, name="small")
    data = labeled(
        {"input": "red", "questions": {"x": {**QUESTIONS["q"].model_dump(), "label": True}}}
    )
    assert (
        fit(engine, None, iter([data]), tmp_path / "ok.safetensors")["calibration_questions"] == 1
    )
    before = engine.info()["head_sha256"]
    engine.head.temperature.add_(1)
    assert before != engine.info()["head_sha256"]
    data.targets["x"] = [0.5, 0.5]
    with pytest.raises(ValueError, match="one target"):
        fit(engine, None, iter([data]), tmp_path / "bad.safetensors")
