"""Fit Perch classifiers before opening a new observer-disjoint wildlife test set."""

import argparse
import csv
import hashlib
import json
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import wildlife_holdout
from audio_transfer import development, example, panels
from transfer import grouped_interval
from zero_shot import fingerprint

from mmev import SoundEncoder, fit_sound, load_audio, media
from mmev.evaluation import metrics
from mmev.sound_models import MODELS

TAXONOMY = "75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e"
TAXONOMY_SHA = "1f5362fb80c4e00361d2b5be21c24c5afd7b97bb4be653be5fff46d7b999547a"
LABELS_SHA = "e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057"
CLASSES = {"Amphibian": "Amphibia", "Bird": "Aves", "Insect": "Insecta"}
METHODS = ("embedding42", "grouped42", "embedding222", "grouped222")


def fetch(path, url, digest):
    if not path.exists():
        with urlopen(url, timeout=180) as response:
            raw = response.read(64_000_001)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected download for {path.name}")
        path.write_bytes(raw)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unexpected cached {path.name}")
    return path


def taxonomy(cache):
    """Join model output names to biological classes. No observation data is used."""
    cache.mkdir(parents=True, exist_ok=True)
    repo, rev, _, _ = MODELS["perch"]
    labels = fetch(
        cache / "labels.csv", f"https://huggingface.co/{repo}/resolve/{rev}/labels.csv", LABELS_SHA
    )
    path = fetch(
        cache / "taxo.sqlite",
        f"https://raw.githubusercontent.com/google-research/perch-hoplite/{TAXONOMY}/perch_hoplite/taxonomy/taxonomy_database.sqlite",
        TAXONOMY_SHA,
    )
    with labels.open(newline="", encoding="utf-8") as stream:
        names = [r[0] for r in csv.reader(stream)][1:]
    wanted = set(names) | set(CLASSES.values())
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        blobs = db.execute(
            "SELECT source_uids, target_uids FROM mappings WHERE name='inat2026_species_to_classes'"
        ).fetchone()
        ids = {s: i for i, s in db.execute("SELECT uid, value FROM strings") if s in wanted}
    # This pinned Hoplite database stores a one-byte type tag then little-endian uint32 IDs.
    source, target = (np.frombuffer(zlib.decompress(b), dtype="<u4", offset=1) for b in blobs)
    lookup = np.zeros(max(int(source.max()), max(ids.values())) + 1, dtype=np.uint32)
    lookup[source] = target
    classes = lookup[[ids[n] for n in names]]
    groups = {k: np.flatnonzero(classes == ids[v]).tolist() for k, v in CLASSES.items()}
    if len(names) != 14795 or [len(g) for g in groups.values()] != [1254, 10252, 2092]:
        raise ValueError("Taxonomy coverage changed")
    return groups


def train(cache, heads, perch):
    groups = taxonomy(cache)
    root, rows, folds = development(cache, "wildlife")
    small = [(fold, example(root, r)) for fold, r in zip(folds, rows, strict=True)]
    pooled = [("original", ex) for _, ex in small]
    for split, folder, records in panels("wildlife", cache):
        pooled.extend((split, example(folder, r)) for r in records)
    if len(small) != 42 or len(pooled) != 222:
        raise ValueError("Expected the three original cohorts")
    report = dict(
        taxonomy_sha256=TAXONOMY_SHA,
        labels_sha256=LABELS_SHA,
        groups_sha256=fingerprint(groups),
        fits={},
    )
    for key, mapping in (("embedding", None), ("grouped", groups)):
        encoder = SoundEncoder("perch", model_path=perch, groups=mapping)
        for data in (small, pooled):
            name = key + str(len(data))
            plan = fit_sound(encoder, data)
            plan.selected.save(heads / f"{name}.safetensors")
            report["fits"][name] = plan.report()
            print(name, plan.correct_by_layer[0], "/", len(data), flush=True)
    (heads / "groups.json").write_text(json.dumps(groups) + "\n")
    (heads / "training.json").write_text(json.dumps(report, indent=2) + "\n")


def summarize(predictions, y):
    """Keep all predictions on the same observer order for paired comparisons."""
    if set(predictions) != set(METHODS) or any(len(p) != len(y) for p in predictions.values()):
        raise ValueError("Incomplete predictions")
    labels = list(CLASSES)
    truth = np.array([labels.index(t) for t in y])

    def interval(values):
        return grouped_interval({i: [float(v)] for i, v in enumerate(values)})

    results, correct, loss = {}, {}, {}
    for name, p in predictions.items():
        p = np.asarray(p, dtype=float)
        if p.shape != (len(y), len(labels)) or (p < 0).any() or not np.allclose(p.sum(1), 1):
            raise ValueError("Invalid probabilities")
        top = p.argmax(1)
        accepted = p.max(1) >= 0.90
        hit = correct[name] = (top == truth).astype(int)
        gold = np.eye(len(labels))[truth]
        loss[name] = np.square(p - gold).sum(1)
        results[name] = dict(
            **metrics(list(zip(p, gold, strict=True))),
            ci95=interval(hit),
            accepted_at_90=int(accepted.sum()),
            accepted_errors=int(((hit == 0) & accepted).sum()),
            confusion={
                t: {k: int(((truth == i) & (top == j)).sum()) for j, k in enumerate(labels)}
                for i, t in enumerate(labels)
            },
        )
    paired = {}
    for name in METHODS[:-1]:
        change = correct["grouped222"] - correct[name]
        paired[name] = dict(
            fixed=int((change == 1).sum()),
            broken=int((change == -1).sum()),
            delta_ci95=interval(change),
            brier_delta_ci95=interval(loss["grouped222"] - loss[name]),
        )
    return dict(methods=results, grouped222_minus=paired)


def evaluate(folder, heads, perch):
    report = json.loads((heads / "training.json").read_text())
    models = {k: load_audio(heads / f"{k}.safetensors", model_path=perch) for k in METHODS}
    for key, model in models.items():
        if model.info() != report["fits"][key]["selected"] or list(model.question.criteria) != list(
            CLASSES
        ):
            raise ValueError("Fitted classifier changed")
    rows = wildlife_holdout.build(folder)
    files = sorted(row["files"][0] for row in rows)
    # Complete inference with opaque file names before joining reference labels.
    predictions = {k: [] for k in models}
    for file in files:
        block = media(folder / file)
        for k, m in models.items():
            probs = m.classify(block).answers["class"].probabilities
            predictions[k].append([probs[t] for t in CLASSES])
    answers = {r["files"][0]: r["questions"]["classify"]["label"] for r in rows}
    if len(answers) != len(files):
        raise ValueError("Repeated recording")
    report["holdout_sha256"] = wildlife_holdout.SHA256
    report["test"] = summarize(predictions, [answers[f] for f in files])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/audio-transfer"))
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--perch-path", type=Path)
    parser.add_argument(
        "--out", type=Path, help="Evaluate previously fitted heads and write the test report"
    )
    args = parser.parse_args()
    if args.out is None:
        if any((args.heads / f"{k}.safetensors").exists() for k in METHODS):
            parser.error("Use a new folder to fit or pass --out to score existing classifiers")
        train(args.cache, args.heads, args.perch_path)
    else:
        report = evaluate(args.cache / "wildlife" / "holdout", args.heads, args.perch_path)
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
