"""Exercise the local playground's file picker, decoders and model outputs in Chrome."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urljoin, urlsplit

import imageio_ffmpeg
from PIL import Image
from pillow_heif import register_heif_opener
from playwright.sync_api import sync_playwright

from mmev.benchmarks import _records, _sound
from mmev.evaluation import metrics
from mmev.media import decode, media

AUDIO = {
    "wav": "-c:a pcm_s16le",
    "mp3": "-c:a libmp3lame",
    "aiff": "-c:a pcm_s16be",
    "m4a": "-c:a aac",
    "aac": "-c:a aac",
    "flac": "-c:a flac",
    "ogg": "-c:a libvorbis",
    "opus": "-c:a libopus",
    "webm": "-c:a libopus",
    "l16": "-ar 16000 -f s16be",
    "alaw": "-ar 8000 -f alaw",
    "mulaw": "-ar 8000 -f mulaw",
}
VIDEO = {
    "mp4": "libx264",
    "mov": "libx264",
    "mpeg": "mpeg1video",
    "avi": "mpeg4",
    "webm": "libvpx",
    "wmv": "wmv2",
    "flv": "flv",
    "3gp": "mpeg4",
}


def fixtures(page, root):
    """Encode known content into each format without redistributing the source data."""
    for name in ("chelsea.png", "sample.wav"):
        response = page.request.get(urljoin(page.url, "media/" + name))
        if not response.ok:
            raise RuntimeError(f"Could not load {name}")
        (root / name).write_bytes(response.body())
    return encode_cases(root)


def encode_cases(root):
    """Use the same image and audio encodings for browser and packed-model checks."""
    out = root / "cases"
    out.mkdir()
    register_heif_opener()
    with Image.open(root / "chelsea.png") as original:
        photo = original.convert("RGB")
    for suffix in ("jpg", "png", "webp", "heic", "heif", "gif", "tiff", "bmp", "pdf"):
        photo.save(out / f"cat.{suffix}", format="HEIF" if suffix in {"heif", "heic"} else None)
    ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-nostdin"]
    for ext, options in AUDIO.items():
        subprocess.run(
            [*ffmpeg, "-i", root / "sample.wav", *options.split(), out / f"dog.{ext}"], check=True
        )
    for ext, codec in VIDEO.items():
        args = ["-vf", "scale=352:240", "-t", "1", "-r", "25", "-pix_fmt", "yuv420p", "-c:v"]
        subprocess.run(
            [*ffmpeg, "-loop", "1", "-i", out / "cat.png", *args, codec, out / f"cat.{ext}"],
            check=True,
        )
    text = "Shares rose after the central bank cut rates."
    (out / "topic.txt").write_text(text)
    (out / "topic.json").write_text(json.dumps({"news": text}))
    return sorted(out.iterdir())


def classify(page, path):
    page.locator("#pick").set_input_files(path)
    if path.suffix in {".txt", ".json"}:
        page.wait_for_function(
            "text => document.querySelector('#input').value === text", arg=path.read_text()
        )
        page.locator("#run").click()
        page.locator("#run:enabled").wait_for(timeout=180000)
        return page.locator("#out h3").first.inner_text()
    page.locator("#filenames").get_by_text(path.name, exact=True).wait_for()
    if page.locator("#captions").is_visible():
        page.locator("#captions").fill("A cat\nA dog\nA bird\nA horse")
    page.locator("#analyze").click()
    page.locator("#analyze:enabled").wait_for(timeout=180000)
    if not page.locator("#mediaJson").is_visible():
        raise RuntimeError(f"{path.name} failed. " + page.locator("#progress").inner_text())
    page.locator("#mediaJson").click()
    result = json.loads(page.locator("#record").inner_text())["results"][0]
    page.locator("#close").click()
    return result["probabilities"]


def sound_fold(page, cache):
    rows = _records("esc10", cache, esc_fold=5)
    labels = sorted({r["category"] for r in rows})
    digest = hashlib.sha256()
    for row in rows:
        _sound(row, dict.fromkeys(labels), cache)
        digest.update(hashlib.sha256((cache / row["filename"]).read_bytes()).digest())
    if digest.hexdigest() != "3917daecb32145f4ca1e551024805b4d8a1a54588f61640cf2caa7cc3a36b4a8":
        raise ValueError("Unexpected fold 5 inputs")
    pairs = []
    for row in rows:
        prediction = classify(page, cache / row["filename"])
        pairs.append(([prediction[k] for k in labels], [int(k == row["category"]) for k in labels]))
    print(json.dumps(metrics(pairs), indent=2))


def check_controls(page):
    modes = page.locator("#modes button")
    if modes.all_text_contents() != ["Image", "Video", "Audio", "PDF", "Text & JSON"]:
        raise AssertionError("Every input mode needs a visible label")
    if modes.locator("svg.icon[aria-hidden=true] path").count() != 5:
        raise AssertionError("Each label needs one decorative SVG icon")
    page.set_viewport_size({"width": 375, "height": 812})
    for mode in modes.all():
        mode.click()
        if mode.get_attribute("aria-pressed") != "true":
            raise AssertionError(f"Missing active state on {mode.inner_text()}")
        if page.evaluate("document.body.scrollWidth > window.innerWidth"):
            raise AssertionError(f"Horizontal overflow on {mode.inner_text()}")
        if page.evaluate(r"/\p{Extended_Pictographic}/u.test(document.body.innerText)"):
            raise AssertionError("Use SVG icons in the default interface")
    page.set_viewport_size({"width": 1280, "height": 900})
    modes.first.click()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8010/compact/")
    parser.add_argument("--esc-cache", type=Path, help="Also evaluate 80 ESC-10 fold 5 files")
    args = parser.parse_args()
    with sync_playwright() as pw, TemporaryDirectory() as tmp:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))

        def observe(request):
            url = urlsplit(request.url)
            if request.method != "GET" or (
                url.scheme in {"http", "https"} and url.netloc != urlsplit(args.url).netloc
            ):
                errors.append(f"Unexpected request {request.method} {url.netloc}")

        page.on("request", observe)
        page.goto(args.url, timeout=90000)
        page.locator("#modes button").first.wait_for()
        check_controls(page)
        paths = fixtures(page, Path(tmp))
        for path in paths:
            if not decode([media(path)]):
                raise AssertionError(f"Empty Python decode of {path.name}")
            predicted = classify(page, path)
            label = predicted if isinstance(predicted, str) else max(predicted, key=predicted.get)
            expected = {"cat": "A cat", "dog": "dog", "topic": "Business"}[path.stem]
            print(path.name, label, flush=True)
            if label != expected:
                raise AssertionError(f"Expected {expected} for {path.name}")
        print(f"{len(paths)} fixtures passed")
        if args.esc_cache:
            sound_fold(page, args.esc_cache)
        browser.close()
        if errors:
            raise AssertionError(errors)


if __name__ == "__main__":
    main()
