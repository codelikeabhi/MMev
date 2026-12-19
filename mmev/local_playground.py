"""Serve the packaged UI and pinned browser models from a private temporary directory."""

import hashlib
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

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
    # Never serve the working tree or the user's cache. Only unpack verified release files.
    from .model import MMev
    from .server import create_app

    with TemporaryDirectory(prefix="mmev-") as tmp:
        site = Path(tmp)
        shutil.copytree(Path(__file__).with_name("playground"), site, dirs_exist_ok=True)
        shutil.copyfile(site / "compact.html", site / "index.html")
        for release, digest in BUNDLES:
            with ZipFile(verified_bundle(cache, release, digest, offline)) as bundle:
                bundle.extractall(site)
        app = FastAPI(openapi_url=None)
        app.mount(
            "/full",
            create_app(None, loader=lambda: MMev(model_path=model_path, offline=offline)),
        )
        app.mount("/", StaticFiles(directory=site, html=True))
        yield app
