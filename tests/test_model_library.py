from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient

from mmev.local_playground import browser_app
from mmev.model import available_devices, resolve_model
from mmev.model_library import ModelLibrary
from mmev.server import create_app

LOCAL = {"X-MMev-Workspace": "local"}
ROUTE = "/v1/workspace"
QUERY = {"input": "red", "questions": {"color": {"type": "noul", "instructions": "Red?"}}}


@pytest.fixture
def workspace(tmp_path, checkpoint):
    with (
        browser_app(tmp_path, offline=True, model_path=[checkpoint]) as app,
        TestClient(app, base_url="http://127.0.0.1:8010", headers=LOCAL) as client,
    ):
        yield client


def switch(client, action, profile=None):
    version = client.get(ROUTE).json()["generation"]
    return client.post(ROUTE, json=dict(generation=version, action=action, profile=profile))


def test_local_controls_isolated(workspace, tmp_path):
    assert TestClient(create_app(None)).get(ROUTE).status_code == 404
    assert workspace.get(ROUTE, headers={"X-MMev-Workspace": ""}).status_code == 403
    assert workspace.get(ROUTE, headers={"Origin": "https://example.org"}).status_code == 403
    assert workspace.get(ROUTE, headers={"Host": "example.org"}).status_code == 403
    assert workspace.get(ROUTE).headers["cache-control"] == "no-store"
    assert workspace.get("/profiles.json").status_code == 404
    assert workspace.get("/compact/profiles.json").status_code == 404
    assert workspace.post("/v1/decisions", json=QUERY).status_code == 503
    assert workspace.get("/compact/").status_code == 503
    assert workspace.get("/").status_code == 200
    assert not (tmp_path / "profiles.json").exists()


def test_switch_configure_persist_unload(workspace, tmp_path, checkpoint):
    initial = workspace.get(ROUTE).json()
    assert initial["preferred"] == checkpoint.name
    cfg = dict(name="local", device="cpu", path=str(checkpoint))
    a = switch(workspace, "load", cfg).json()
    assert a["active"] == "local" and a["data"][0]["packed"]
    assert str(checkpoint) not in workspace.get("/v1/models").text
    assert workspace.post("/v1/decisions", json=QUERY).status_code == 200
    assert switch(workspace, "load", cfg).json()["generation"] == a["generation"]
    assert switch(workspace, "forget", cfg).status_code == 422
    updated = {**cfg, "name": "balanced", "balance_choices": True}
    b = switch(workspace, "load", updated).json()
    assert b["data"][0]["balance_choices"]
    stale = {"X-MMev-Generation": a["generation"]}
    for route in ("decisions", "compare"):
        assert workspace.post("/v1/" + route, json=QUERY, headers=stale).status_code == 409
    assert (
        workspace.post(ROUTE, json=dict(action="unload", generation=a["generation"])).status_code
        == 409
    )
    assert workspace.get(ROUTE).json()["active"] == "balanced"
    saved = ModelLibrary(tmp_path)
    assert saved.profiles["balanced"].balance_choices
    assert saved.model is None
    assert switch(workspace, "unload").json()["data"] == []
    assert switch(workspace, "forget", cfg).status_code == 200
    assert "local" not in ModelLibrary(tmp_path).profiles
    assert (checkpoint / "model.safetensors").is_file()


def test_invalid_and_failed_load_recovery(workspace, checkpoint, monkeypatch):
    good = dict(name="original", path=str(checkpoint), device="cpu")
    first = switch(workspace, "load", good).json()
    for path in ("/missing/folder", "", "https://example.org/checkpoint"):
        assert switch(workspace, "load", dict(name="unknown", path=path)).status_code == 422
    assert workspace.get(ROUTE).json()["generation"] == first["generation"]
    original = ModelLibrary.load

    def simulate(self, profile):
        assert self.model is None
        if profile.name == "broken":
            raise RuntimeError("private folder name")
        return original(self, profile)

    monkeypatch.setattr(ModelLibrary, "load", simulate)
    failure = switch(workspace, "load", {**good, "name": "broken"})
    assert failure.status_code == 422
    assert "private folder" not in failure.text
    current = workspace.get(ROUTE).json()
    assert current["active"] == "original"
    assert "broken" not in [p["name"] for p in current["profiles"]]
    assert workspace.post("/v1/decisions", json=QUERY).status_code == 200


def test_repeated_paths_and_duplicate_names(tmp_path):
    paths = [tmp_path / "one" / "same", tmp_path / "two" / "same"]
    library = ModelLibrary(tmp_path, paths + paths)
    assert [Path(p.path) for p in library.profiles.values() if p.path] == paths
    assert len(library.profiles) == 3


@pytest.mark.parametrize(
    "key,runtime",
    [("cpu", "CPU"), ("cuda", "CUDA"), ("cuda", "ROCm"), ("mps", "Metal"), ("xpu", "XPU")],
)
def test_device_discovery_and_automatic_selection(workspace, checkpoint, monkeypatch, key, runtime):
    # Exercise discovery and configuration only. No simulated device executes a model.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: key == "cuda")
    monkeypatch.setattr(torch.version, "hip", "test" if runtime == "ROCm" else None, raising=False)
    monkeypatch.setattr(
        torch.backends, "mps", SimpleNamespace(is_available=lambda: key == "mps"), raising=False
    )
    monkeypatch.setattr(
        torch, "xpu", SimpleNamespace(is_available=lambda: key == "xpu"), raising=False
    )
    expected = {key: runtime, "cpu": "CPU"}
    assert available_devices() == expected
    assert workspace.get(ROUTE).json()["devices"] == expected
    assert workspace.get("/v1/models?include_question=true").json()["devices"] == expected
    assert resolve_model(None, checkpoint, None, True, "auto")[-1].type == key


def test_unavailable_accelerator_keeps_current_model(workspace, checkpoint, monkeypatch):
    monkeypatch.setattr("mmev.model_library.available_devices", lambda: {"cpu": "CPU"})
    profile = dict(name="local", path=str(checkpoint), device="cpu")
    loaded = switch(workspace, "load", profile).json()
    for device in ("mps", "cuda", "xpu"):
        response = switch(workspace, "load", {**profile, "device": device})
        assert response.status_code == 422
        assert "unavailable" in response.json()["detail"]
    assert workspace.get(ROUTE).json()["generation"] == loaded["generation"]
    assert workspace.post("/v1/decisions", json=QUERY).status_code == 200
