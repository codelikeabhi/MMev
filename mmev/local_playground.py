"""Serve the packaged UI and pinned browser models from a private temporary directory."""

import hashlib
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from urllib.request import urlopen
from zipfile import ZipFile

from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .model_library import ModelLibrary
from .server import create_app

RELEASES = "https://github.com/codelikeabhi/MMev/releases/download"
BUNDLES = (
    (
        "v0.4.0/browser-assets-v1.zip",
        "7c9588055caa74d94a3da528b08dd88dcec8eec27550bb2f8e1e86feafabcff7",
    ),
    (
        "v0.5.0/media-v1.zip",
        "f414f201fe586d2a4198b37a44bbc9da2bee5f597f19bda809d04d790aa40118",
    ),
)


def verified_bundle(cache, release, digest, offline):
    path = cache / Path(release).name

    def valid(candidate):
        with candidate.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest() == digest

    if path.is_file() and valid(path):
        return path
    if offline:
        raise ValueError(f"Missing or invalid {path}. Run mmev playground without --offline first.")
    cache.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path.name} to {cache}", file=sys.stderr)
    with TemporaryDirectory(dir=cache) as tmp:
        download = Path(tmp) / path.name
        with urlopen(f"{RELEASES}/{release}", timeout=90) as response, download.open("wb") as out:
            shutil.copyfileobj(response, out)
        if not valid(download):
            raise ValueError(f"SHA-256 mismatch for {path.name}. Download discarded.")
        download.replace(path)
    return path


@contextmanager
def browser_app(cache, *, offline=False, model_path=None):
    paths = model_path if isinstance(model_path, list) else ([model_path] if model_path else [])
    library = ModelLibrary(cache, paths, offline)
    app = create_app(None, library=library)

    @app.get("/full/", include_in_schema=False)
    def previous():
        return RedirectResponse("/", status_code=307)

    with TemporaryDirectory(prefix="mmev-") as tmp:
        site = Path(tmp)
        lock = Lock()
        assets = Path(__file__).with_name("playground")

        @app.get("/compact/", include_in_schema=False)
        def compact():
            with lock:
                if not (site / "compact.html").exists():
                    try:
                        for release, digest in BUNDLES:
                            with ZipFile(
                                verified_bundle(cache, release, digest, offline)
                            ) as bundle:
                                bundle.extractall(site)
                        shutil.copytree(assets, site, dirs_exist_ok=True)
                    except (ValueError, OSError):
                        return HTMLResponse(
                            '<p>Browser models unavailable. Check the model cache or reconnect and retry.</p><a href="/">Return to the multimodal playground</a>',
                            status_code=503,
                        )
            return FileResponse(site / "compact.html")

        app.mount("/compact", StaticFiles(directory=site))
        yield app
