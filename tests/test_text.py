import pytest
import torch
from fastapi.testclient import TestClient
from transformers import BertConfig, BertModel, BertTokenizer

from mmev import BertTextEncoder, Choice, Specialist, fit_text
from mmev.benchmarks import transfer_example
from mmev.server import create_app
from mmev.text import select_depth


@pytest.fixture
def bert(tmp_path):
    tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "a",
        "b",
        "c",
        "d",
        "e",
        "f",
        "g",
        "h",
        "i",
        "j",
    ]
    tokenizer = BertTokenizer(vocab={word: i for i, word in enumerate(tokens)})
    tokenizer.save_pretrained(tmp_path)
    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        num_hidden_layers=3,
        num_attention_heads=2,
        intermediate_size=20,
        max_position_embeddings=32,
    )
    BertModel(config).save_pretrained(tmp_path)
    return dict(model_path=tmp_path, device="cpu", max_length=8)


def test_validation_only():
    assert select_depth([0.51, 0.72, 0.725, 0.69]) == 2
    assert select_depth([0.52, 0.7, 0.73, 0.79]) == 4
    assert select_depth([0.5, 0.5], 0) == 1
    for invalid in [[], [1.01], [-1], [float("nan")]]:
        with pytest.raises(ValueError):
            select_depth(invalid)
    with pytest.raises(ValueError):
        select_depth([1], -1)


def test_real_prefix(bert):
    full = BertTextEncoder(**bert)
    short = BertTextEncoder(layers=1, **bert)
    assert len(short.tower.encoder.layer) == 1
    assert full.signature != short.signature
    batch = ["a b c", "a", "b c"]
    torch.testing.assert_close(full.encode(batch, probe=True)[:, 0], short.encode(batch))
    torch.testing.assert_close(short("a"), short.encode(batch)[1])
    for depth in [0, 4, True]:
        with pytest.raises(ValueError):
            BertTextEncoder(layers=depth, **bert)


def test_fit_and_reload(bert, tmp_path):
    q = Choice(instructions="First?", criteria={"yes": None, "no": None})
    fit = [("a", "yes"), ("b", "no"), ("a b", "yes"), ("b a", "no")]
    val = [("c", "yes"), ("d", "no")]
    cal = [("e", "yes"), ("f", "no")]
    plan = fit_text(q, fit, val, cal, tolerance=1, **bert)
    assert plan.layers == 1 and len(plan.accuracies) == 3
    p = tmp_path / "saved.safetensors"
    plan.selected.save(p)
    model = Specialist.load(BertTextEncoder(layers=plan.layers, **bert), p)
    assert model.classify("a") == plan.selected.classify("a")
    with pytest.raises(ValueError, match="match"):
        Specialist.load(plan.full.encoder, p)
    with pytest.raises(ValueError, match="overlap"):
        fit_text(q, fit, val, [("A", "yes")], **bert)
    with pytest.raises(ValueError, match="overlap"):
        fit_text(q, fit, [("a b c d e f g", "yes")], [("a b c d e f h", "no")], **bert)


def test_transfer_input_is_blind():
    row = {
        "state": {"case": "Example"},
        "_meta": {"source": "hidden", "variant": "permuted"},
        "questions": {
            "test": {
                "type": "noul",
                "instructions": "Is it true?",
                "criteria": {"true": "supported", "false": "unsupported"},
                "src": "hidden",
                "label": True,
            }
        },
    }
    ex = transfer_example(row)
    assert ex.request.questions["test"].criteria.true_description == "supported"
    assert "hidden" not in ex.request.model_dump_json()
    assert ex.targets["test"] == [0, 1]
    assert "label" in row["questions"]["test"]


def test_playground_assets():
    client = TestClient(create_app(None))
    response = client.get("/")
    assert 'data-mode="server"' in response.text
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
    assert "/v1/decisions" in client.get("/app.js").text
    assert client.get("/style.css").headers["content-type"].startswith("text/css")
    assert client.get("/icons.js").status_code == 200
    assert client.get("/mark.svg").headers["content-type"].startswith("image/svg+xml")
    for name in ("space-grotesk", "plex-mono"):
        assert client.get(f"/fonts/{name}.woff2").content.startswith(b"wOF2")
        assert "SIL OPEN FONT LICENSE" in client.get(f"/fonts/{name}-LICENSE.txt").text.upper()
    assert client.get("/server.py").status_code == 404


def test_playground_uses_official_test_counts():
    import json
    from pathlib import Path

    root = Path(__file__).parents[1]
    profiles = json.loads((root / "mmev/playground/test-profiles.json").read_text())
    assert set(profiles) == {"ag_news", "dbpedia_14", "trec"}
    for task, profile in profiles.items():
        report = json.loads((root / "results/v0.4.0" / (task + ".json")).read_text())
        assert len(profile["correct"]) == report["depth"]
        assert (
            profile["selected"] == report["layers"] == select_depth(report["validation_accuracy"])
        )
        assert 0 <= min(profile["correct"]) <= max(profile["correct"]) <= profile["n"]
        for arm, layer in (("selected", profile["selected"]), ("full", report["depth"])):
            assert profile["n"] == report[arm]["questions"]
            assert profile["correct"][layer - 1] == report[arm]["correct"]
