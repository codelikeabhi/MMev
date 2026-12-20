import pytest
import torch
from fastapi.testclient import TestClient

from mmev import MMev
from mmev.checkpoint import HEAD, MANIFEST, export_checkpoint
from mmev.local_playground import browser_app

QUERY = dict(
    input="A paid invoice",
    questions={
        "paid": dict(type="noul", instructions="Has it been paid?"),
        "status": dict(
            type="choice", instructions="Status?", criteria={"settled": None, "due": None}
        ),
        "level": dict(type="score", instructions="Coverage?", criteria=["none", "half", "all"]),
    },
)


def bundle(checkpoint, tmp_path):
    engine = MMev(model_path=checkpoint, device="cpu")
    with torch.no_grad():
        engine.head.temperature.fill_(1.25)
        engine.head.weight[0, 0].add_(1.0)
    folder = tmp_path / "local"
    export_checkpoint(
        checkpoint, folder, engine.head, name="candidate", backbone="tiny", revision="v1"
    )
    return folder, engine


def test_portable_checkpoint(checkpoint, tmp_path):
    folder, engine = bundle(checkpoint, tmp_path)
    moved = folder.rename(tmp_path / "renamed")
    model = MMev.from_pretrained(moved, device="cpu")
    assert model.info()["id"] == "candidate"
    assert engine.info()["head_sha256"] == model.info()["head_sha256"]
    assert model.decide(**QUERY).answers == engine.decide(**QUERY).answers
    with pytest.raises(ValueError, match="already defines"):
        MMev(model_path=moved, head=moved / HEAD)
    with pytest.raises(ValueError, match="already defines"):
        MMev(model_path=moved, backend="transformers")
    with pytest.raises(FileExistsError):
        export_checkpoint(
            checkpoint, moved, engine.head, name="next", backbone="tiny", revision="v1"
        )


@pytest.mark.parametrize(
    "filename", [HEAD, "model.safetensors", "chat_template.jinja", "tokenizer.json"]
)
def test_changed_checkpoint(checkpoint, tmp_path, filename):
    folder, _ = bundle(checkpoint, tmp_path)
    (folder / filename).write_bytes(b"modified")
    with pytest.raises(ValueError, match="checksum mismatch"):
        MMev.from_pretrained(folder)


def test_missing_manifest(checkpoint, tmp_path):
    folder, _ = bundle(checkpoint, tmp_path)
    (folder / MANIFEST).unlink()
    with pytest.raises(ValueError, match="mmev.json"):
        MMev.from_pretrained(folder)
    with pytest.raises(ValueError, match="mmev.json"):
        MMev(model_path=folder)


def test_local_profile_uses_trained_weights(checkpoint, tmp_path):
    path, engine = bundle(checkpoint, tmp_path)
    with (
        browser_app(tmp_path / "cache", offline=True, model_path=path) as app,
        TestClient(app, base_url="http://127.0.0.1") as client,
    ):
        headers = {"X-MMev-Workspace": "local"}
        info = client.get("/v1/workspace", headers=headers).json()
        profile = next(p for p in info["profiles"] if p["name"] == path.name)
        profile["device"] = "cpu"
        r = client.post(
            "/v1/workspace",
            headers=headers,
            json={"action": "load", "profile": profile, "generation": info["generation"]},
        )
        assert r.status_code == 200, r.text
        model = r.json()["data"][0]
        assert model["head_sha256"] == engine.info()["head_sha256"]
        assert model["temperature"] == 1.25


def test_hub_snapshot_uses_local_verifier(checkpoint, tmp_path, monkeypatch):
    from mmev.checkpoint import BACKBONE_FILES

    folder, engine = bundle(checkpoint, tmp_path)
    revision = "a" * 40
    calls = []

    def resolve(**kwargs):
        calls.append(kwargs)
        return str(folder)

    monkeypatch.setattr("huggingface_hub.snapshot_download", resolve)
    with pytest.raises(ValueError, match="commit hash"):
        MMev.from_hub("someone/fixture", revision="main")
    assert not calls
    kwargs = dict(revision=revision, offline=True, device="cpu", cache_dir=tmp_path)
    loaded = MMev.from_hub("someone/fixture", **kwargs)
    assert loaded.info()["head_sha256"] == engine.info()["head_sha256"]
    assert calls == [
        dict(
            repo_id="someone/fixture",
            revision=revision,
            cache_dir=tmp_path,
            local_files_only=True,
            allow_patterns=[MANIFEST, HEAD, *BACKBONE_FILES],
        )
    ]
    (folder / HEAD).write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum mismatch"):
        MMev.from_hub("someone/fixture", **kwargs)
