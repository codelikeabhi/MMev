import hashlib
import io
import sys
from zipfile import ZipFile

import pytest
import uvicorn
from fastapi.testclient import TestClient

from mmev import cli, local_playground


def bundle_bytes():
    data = io.BytesIO()
    with ZipFile(data, "w") as archive:
        archive.writestr("assets/model.json", "{}")
        archive.writestr("media/example.png", b"image")
    return data.getvalue()


def test_local_playground_download_and_offline(monkeypatch, tmp_path):
    contents = bundle_bytes()
    digest = hashlib.sha256(contents).hexdigest()
    monkeypatch.setattr(local_playground, "BUNDLES", [("v1/samples.zip", digest)])
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(contents)

    monkeypatch.setattr(local_playground, "urlopen", download)
    (tmp_path / "private.txt").write_text("private")
    for offline in (False, True, False):
        cache_ready = (tmp_path / "samples.zip").exists()
        with (
            local_playground.browser_app(tmp_path, offline=offline) as app,
            TestClient(app) as client,
        ):
            assert 'data-mode="server"' in client.get("/").text
            assert 'data-mode="server"' in client.get("/full/").text
            assert client.get("/v1/models").json()["workspace"]
            assert client.get("/v1/models").json()["data"] == []
            for path in ("/", "/models.js", "/icons.js", "/app.js", "/style.css", "/workspace.css"):
                response = client.get(path)
                assert response.status_code == 200
                assert response.headers["cache-control"] == "no-cache"
            assert not calls or cache_ready
            assert 'data-mode="browser"' in client.get("/compact/").text
            assert client.get("/compact/assets/model.json").json() == {}
            assert client.get("/compact/media/example.png").content == b"image"
            assert client.get("/compact/test-profiles.json").json()["trec"]["n"] == 500
            assert client.get("/private.txt").status_code == 404
            assert client.get("/samples.zip").status_code == 404
            assert client.post("/v1/decisions", json={}).status_code == 422
    assert calls == [f"{local_playground.RELEASES}/v1/samples.zip"]


def test_missing_or_damaged_bundle(monkeypatch, tmp_path):
    def no_download(*args, **kwargs):
        pytest.fail("Offline mode attempted a download")

    monkeypatch.setattr(local_playground, "urlopen", no_download)
    args = tmp_path, "v1/samples.zip", hashlib.sha256(bundle_bytes()).hexdigest()
    with pytest.raises(ValueError, match="--offline"):
        local_playground.verified_bundle(*args, offline=True)
    path = tmp_path / "samples.zip"
    path.write_bytes(b"partial")
    with pytest.raises(ValueError, match="--offline"):
        local_playground.verified_bundle(*args, offline=True)
    monkeypatch.setattr(local_playground, "urlopen", lambda *a, **kw: io.BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="SHA-256"):
        local_playground.verified_bundle(*args, offline=False)
    assert path.read_bytes() == b"partial"


def test_playground_cli_is_loopback_only(monkeypatch, tmp_path):
    monkeypatch.setattr(local_playground, "BUNDLES", [])
    monkeypatch.setattr(cli, "MMev", lambda *a, **kw: pytest.fail("Unexpected model load"))
    monkeypatch.setattr(sys, "argv", ["mmev", "playground", "--offline", "--cache", str(tmp_path)])
    addresses = []
    monkeypatch.setattr(uvicorn, "run", lambda app, host, port: addresses.append((host, port)))
    cli.main()
    assert addresses == [("127.0.0.1", 8010)]
