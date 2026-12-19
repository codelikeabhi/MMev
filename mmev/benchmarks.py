"""Public benchmark adapters. Download only the selected, versioned evaluation data."""

import base64
import csv
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from .evaluation import Example, labeled
from .media import FORMATS, media
from .packing import options
from .schema import MAX_BYTES, DecisionRequest

JEV_REV = "609a664e81f46e03731600bd7bd9f1b7a61257c5"
KEV_REV = "9709e57a8e373ed96dead4e0d4ac6e9695f5624c"
VIS_REV = "5937b606df041484205b4c8dc8373e283fc2b645"
ESC_REV = "33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6"
JEV = f"https://raw.githubusercontent.com/fstandhartinger/jevbench/{JEV_REV}/datasets/public"
KEV = f"https://raw.githubusercontent.com/jaredpalmer/kev/{KEV_REV}/evals"
VIS = f"https://huggingface.co/datasets/Valen-Team/VisualDecisionBench/resolve/{VIS_REV}"
ESC = f"https://raw.githubusercontent.com/karolpiczak/ESC-50/{ESC_REV}"
SUITES = {
    "esc10": (
        f"{ESC}/meta/esc50.csv",
        "ca660da60191a97de289983a05821c9382d852a38a2ba8428980816b68cf6246",
    ),
    "jev-easy": (
        f"{JEV}/easy.jsonl",
        "231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b",
    ),
    "jev-original": (
        f"{JEV}/original.jsonl",
        "5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180",
    ),
    "jev-hard": (
        f"{JEV}/hard.jsonl",
        "89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb",
    ),
    "kev-hard": (
        f"{KEV}/hard-v1/test.jsonl",
        "246ee92234d33f8e3f10ac6e1542651531b128fd7cc66f3a9964589b77dfa22b",
    ),
    "kev-transfer-dev": (
        f"{KEV}/v4/transfer-v4/development.jsonl",
        "ff374c49c6c9f15f8a56fb274b4a4857d20497eb8dd1ac07ce01560e682a5f2e",
    ),
    "kev-transfer-test": (
        f"{KEV}/v4/transfer-v4/test.jsonl",
        "c30a91274f9b483aac9e4f02ada5dea953b3f1a2829456e0bc07806c4e73b517",
    ),
    "kev-devtools": (
        f"{KEV}/devtools-v1/test.jsonl",
        "2fb7c2a239fef923bcb62c0eee9d6884a608ce30e5e74a4e6b9082787679767f",
    ),
    "visual-image": (
        f"{VIS}/visualdecisionbench_image.jsonl",
        "6c6f3f58234343824734482778236b83920c5e8b7ebaed26276f0040fcc90c4b",
    ),
    "visual-video": (
        f"{VIS}/visualdecisionbench_video.jsonl",
        "0693003c92bc42ae63219905854cb59946422de53da3c66a903ab16653ebea8b",
    ),
}


def pinned_data(suite, cache, url, digest):
    """Read the same versioned bytes whether the dataset is cached or downloaded."""
    path = cache / (suite + Path(url).suffix)
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(url, timeout=90) as response:
            data = response.read(16 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected data for {suite}. Check {path}")
    if not path.exists():
        cache.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
    return data


def _records(suite, cache, *, esc_fold=1):
    data = pinned_data(suite, cache, *SUITES[suite])
    if suite == "esc10":
        rows = csv.DictReader(data.decode().splitlines())
        return [
            r
            for r in rows
            if (esc_fold is None or r["fold"] == str(esc_fold)) and r["esc10"] == "True"
        ]
    rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    if suite == "kev-devtools":
        # Match Kev's all-source release panel. Two records share this ID and
        # both are excluded from the 1,071-question test denominator.
        rows = [r for r in rows if r["_meta"]["id"] != "codereviewer/cls-test/19245"]
    return rows


def _sound(row, criteria, cache):
    name = row["filename"]
    path = cache / name
    if not path.exists():
        with urlopen(f"{ESC}/audio/{name}", timeout=90) as response:
            data = response.read(MAX_BYTES + 1)
        if not data.startswith(b"RIFF") or len(data) > MAX_BYTES:
            raise ValueError("Invalid ESC-10 audio file")
        path.write_bytes(data)
    return labeled(
        {
            "input": media(path),
            "questions": {
                "sound": {
                    "type": "choice",
                    "instructions": "Which sound is present in the recording?",
                    "criteria": criteria,
                    "label": row["category"],
                }
            },
        }
    )


def _jev(row):
    spec = row["question"].copy()
    spec["label"] = row["expected"]
    if spec["type"] == "noul":
        spec["label"] = {"yes": True, "no": False}[row["expected"]]
        spec["criteria"] = {k + "_description": v for k, v in spec["criteria"].items()}
    return labeled({"state": row["state"], "questions": {"q": spec}})


def transfer_example(row):
    """Keep the full prompt and exclude source, variant and labels from inference."""
    questions = {}
    for name, original in row["questions"].items():
        q = original.copy()
        if q["type"] == "noul" and q.get("criteria"):
            q["criteria"] = {k + "_description": v for k, v in q["criteria"].items()}
        questions[name] = q
    return labeled({"state": row["state"], "questions": questions})


def _visual(row, archive):
    request = row["request"]
    blocks = []
    hashes = {asset["path"]: asset["sha256"] for asset in row["assets"]}
    for message in request["state"]["messages"]:
        for part in message["content"]:
            if part["type"] == "text":
                blocks.append(part)
                continue
            path = part[part["type"]]["url"]
            kind, mime, _ = FORMATS[Path(path).suffix.lower()]
            with archive.open(path) as f:
                data = f.read(MAX_BYTES + 1)
            if hashlib.sha256(data).hexdigest() != hashes[path]:
                raise ValueError("Unexpected media content")
            blocks.append(
                {"type": kind, "mime_type": mime, "data": base64.b64encode(data).decode()}
            )
    query = DecisionRequest(input=blocks, questions=request["questions"])
    targets = {
        key: [row["targets"][key]["probabilities"][label] for label in options(q)]
        for key, q in query.questions.items()
    }
    return Example(query, targets)


def benchmark(suite: str, cache: Path, limit: int | None = None, *, esc_fold=1):
    """Take an evenly spaced subset of complete states before running inference."""
    if esc_fold not in range(1, 6):
        raise ValueError("Expected an ESC-10 fold from 1 to 5")
    rows = _records(suite, cache, esc_fold=esc_fold)
    complete_pairs = suite == "jev-original" and (limit is None or limit >= len(rows))
    if suite == "esc10":
        criteria = {r["category"]: r["category"].replace("_", " ") for r in rows}
    if limit is not None:
        if limit < 1:
            raise ValueError("Limit must be positive")
        if limit < len(rows):
            rows = [rows[i * len(rows) // limit] for i in range(limit)]
    if suite == "esc10":
        for row in rows:
            yield _sound(row, criteria, cache)
    elif suite.startswith("kev-transfer-"):
        for row in rows:
            yield transfer_example(row)
    elif suite.startswith("visual-"):
        from huggingface_hub import hf_hub_download

        path = cache / "assets.zip"
        if not path.exists():
            hf_hub_download(
                "Valen-Team/VisualDecisionBench",
                "assets.zip",
                repo_type="dataset",
                revision=VIS_REV,
                local_dir=cache,
            )
        with ZipFile(path) as archive:
            for row in rows:
                yield _visual(row, archive)
    else:
        for row in rows:
            example = _jev(row) if suite.startswith("jev-") else labeled(row)
            if complete_pairs:
                example.pair_id = row["group"]
            yield example
