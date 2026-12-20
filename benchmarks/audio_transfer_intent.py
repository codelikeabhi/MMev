"""Class transfer from iNaturalist to 120 ESC-50 clips outside ESC-10.

Use for noncommercial evaluation. Karol J. Piczak's ESC-50 collection is
CC BY-NC 3.0 https://creativecommons.org/licenses/by-nc/3.0/. See each credit
at https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE.
Keep the recordings local. Different takes from a Freesound recording stay
in the same bootstrap unit. Only the audio and fixed question reach the server.
"""

import argparse
import base64
import csv
import hashlib
import json
from collections import Counter
from http.client import HTTPConnection
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REVISION = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
URL = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{REVISION}/"
META = "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246"
LICENSE = "f6aec3a3283a2efdcbb1feff334adad7ab17c097bdec0cbb4eebdb9e16886074"
AUDIO = "17a7dbfa25ca8ec145e638aed436d37a0f7cfdf1f75fac41a34d6277a664cfe2"
CATEGORIES = ("frog", "chirping_birds", "crickets")
OPTIONS = {"answer_2": "Amphibians", "answer_1": "Birds", "answer_0": "Insects"}
QUESTION = dict(type="choice", instructions="What type of animal made this call?", criteria=OPTIONS)


def fetch(cache, name, sha=None):
    path = cache / Path(name).name
    if not path.exists():
        with urlopen(URL + name, timeout=60) as response:
            raw = response.read(2_000_001)
        if len(raw) > 2_000_000 or (name.endswith(".wav") and not raw.startswith(b"RIFF")):
            raise ValueError(f"Unexpected bytes for {name}")
        if sha and hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"Unexpected digest for {name}")
        path.write_bytes(raw)
    raw = path.read_bytes()
    if sha and hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"Unexpected digest for {name}")
    return raw


def prepare(cache):
    cache.mkdir(parents=True, exist_ok=True)
    metadata = fetch(cache, "meta/esc50.csv", META)
    fetch(cache, "LICENSE", LICENSE)
    rows = list(csv.DictReader(metadata.decode().splitlines()))
    excluded = {r["src_file"] for r in rows if r["esc10"] == "True"}
    selected = [r for r in rows if r["category"] in CATEGORIES]
    if Counter(r["category"] for r in selected) != dict.fromkeys(CATEGORIES, 40):
        raise ValueError("Incomplete category sample")
    if any(r["src_file"] in excluded or r["esc10"] != "False" for r in selected):
        raise ValueError("ESC-10 recording in transfer set")
    clips = []
    for row in selected:
        raw = fetch(cache, "audio/" + row["filename"])
        clips.append((hashlib.sha256(raw).digest(), row))
    digests = [digest for digest, _ in clips]
    if len(set(digests)) != 120 or hashlib.sha256(b"".join(digests)).hexdigest() != AUDIO:
        raise ValueError("Unexpected ESC-50 recording")
    return sorted(clips)


def api(port, payload=None):
    # Keep this second process small while the server holds the full model.
    conn = HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        if payload is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/decisions", payload, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Local server returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def request_bytes(cache, digest, row):
    raw = (cache / row["filename"]).read_bytes()
    if hashlib.sha256(raw).digest() != digest:
        raise ValueError("Audio changed")
    audio = dict(type="audio", mime_type="audio/wav", data=base64.b64encode(raw).decode())
    return json.dumps(
        dict(input=[audio], questions=dict(classify=QUESTION)), sort_keys=True
    ).encode()


def evaluate(cache, port, out):
    clips = prepare(cache)
    before = api(port)
    (model,) = before["data"]
    identity = {k: model[k] for k in ("id", "revision", "head_sha256", "balance_choices")}
    print(identity, flush=True)
    if identity["balance_choices"]:
        raise ValueError("Turn off choice balancing")
    partial = out.with_suffix(".partial.json")
    saved = dict(model=identity, audio_sha256=AUDIO, question=QUESTION)
    predictions = []
    if partial.exists():
        prior = json.loads(partial.read_bytes())
        predictions = prior.pop("predictions")
        if prior != saved or len(predictions) > len(clips):
            raise ValueError("Recheck the model and question before resuming")
    for i, (digest, row) in enumerate(clips):
        payload = request_bytes(cache, digest, row)
        key = hashlib.sha256(payload).hexdigest()
        if i < len(predictions):
            if predictions[i]["request"] != key:
                raise ValueError("Transfer inputs changed")
            continue
        result = api(port, payload)
        answer = result["answers"]["classify"]
        probs = answer["probabilities"]
        if set(probs) != set(OPTIONS) or answer["choice"] != max(probs, key=probs.get):
            raise ValueError("Unexpected choices")
        predictions.append(dict(request=key, probabilities=[probs[k] for k in OPTIONS]))
        if (i + 1) % 10 == 0:
            if api(port) != before:
                raise ValueError("Server identity changed")
            partial.write_text(json.dumps(dict(**saved, predictions=predictions)))
            print(i + 1, "clips scored", flush=True)
    if api(port) != before:
        raise ValueError("Server identity changed")
    return dict(**saved, predictions=predictions)


def paired_rows(cache, result):
    """Join labels in digest order only after all predictions have been saved."""
    clips = prepare(cache)
    if result["audio_sha256"] != AUDIO or result["question"] != QUESTION:
        raise ValueError("Different recordings or prompt")
    probabilities = np.array([p["probabilities"] for p in result["predictions"]])
    if (
        probabilities.shape != (120, 3)
        or not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(probabilities.sum(1), 1)
    ):
        raise ValueError("Invalid transfer probabilities")
    for (digest, row), prediction in zip(clips, result["predictions"], strict=True):
        if hashlib.sha256(request_bytes(cache, digest, row)).hexdigest() != prediction["request"]:
            raise ValueError("Transfer predictions do not match the saved requests")
    sources = np.array([row["src_file"] for _, row in clips])
    truth = np.array([CATEGORIES.index(row["category"]) for _, row in clips])
    # Resolve ties in the sorted wire key order used by Choice.
    top = len(OPTIONS) - 1 - probabilities[:, ::-1].argmax(1)
    return sources, truth, top, probabilities


def paired(cache, first, second):
    sources, truth, original, _ = paired_rows(cache, first)
    _, _, current, _ = paired_rows(cache, second)
    delta = (current == truth).astype(int) - (original == truth).astype(int)
    interval = cluster_interval(sources, delta)
    return dict(
        v2=summary(cache, first),
        v3=summary(cache, second),
        fixed=int((delta > 0).sum()),
        regressed=int((delta < 0).sum()),
        paired_gain_95=interval,
        heads=[r["model"]["head_sha256"] for r in (first, second)],
        audio_sha256=AUDIO,
        question=QUESTION,
    )


def cluster_interval(sources, values):
    groups = np.unique(sources)
    counts = np.array([[values[sources == k].sum(), (sources == k).sum()] for k in groups])
    draws = np.random.default_rng(42).integers(0, len(groups), size=(10000, len(groups)))
    totals = counts[draws].sum(1)
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()


def summary(cache, result):
    sources, truth, top, probabilities = paired_rows(cache, result)
    accepted = probabilities.max(1) >= 0.9
    correct = top == truth
    return dict(
        clips=len(sources),
        sources=len(set(sources)),
        correct=int(correct.sum()),
        accuracy=float(correct.mean()),
        source_bootstrap_95=cluster_interval(sources, correct),
        brier=float(np.square(probabilities - np.eye(len(OPTIONS))[truth]).sum(1).mean()),
        accepted_at_90=int(accepted.sum()),
        accepted_errors=int((accepted & ~correct).sum()),
        constant_correct=max(Counter(truth.tolist()).values()),
        per_class={
            label: dict(
                clips=int((truth == i).sum()),
                sources=len(set(sources[truth == i])),
                correct=int((correct & (truth == i)).sum()),
                predictions={
                    key: int(((truth == i) & (top == j)).sum())
                    for j, key in enumerate(OPTIONS.values())
                },
            )
            for i, label in enumerate(CATEGORIES)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    task = parser.add_mutually_exclusive_group(required=True)
    task.add_argument("--port", type=int)
    task.add_argument("--compare", nargs=2, type=Path, metavar=("V2", "V3"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.compare:
        result = paired(args.cache, *(json.loads(path.read_bytes()) for path in args.compare))
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return
    result = evaluate(args.cache, args.port, args.out)
    report = summary(args.cache, result)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
