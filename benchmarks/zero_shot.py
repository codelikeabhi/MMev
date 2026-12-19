"""Evaluate the fixed MMev head and its existing cyclic-order baseline on identical files."""

import argparse
import hashlib
import importlib
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from transfer import grouped_interval

from mmev import MMev, media
from mmev.evaluation import distributions, labeled, metrics
from mmev.model import CHECKPOINT, REVISION
from mmev.ordering import balance

WEIGHTS = "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550"
PANELS = ("recent", "sounds", "clips", "documents", "events", "vision", "motion")


def check_weights(path):
    if path:
        with (path / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS:
                raise ValueError("The benchmark requires the original Gemma 4 E2B weights")


def load_model(path):
    check_weights(path)
    return MMev(model_path=path)


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def predict(model, root, rows, destination):
    """Only decoded input blocks and the question schema cross the inference boundary."""
    seen = set()
    with destination.open("w") as out:
        for i, row in enumerate(rows):
            key = row["source"], row["id"]
            if key in seen:
                raise ValueError("Duplicate item within source")
            seen.add(key)
            inputs = [media(root / path) for path in row["files"]]
            example = labeled(dict(input=inputs, questions=row["questions"]))
            req = example.request
            first = model.predict(req)
            second = balance(req, model.predict)
            for name, (_, p, y), (_, q, _) in zip(
                req.questions,
                distributions(example, first),
                distributions(example, second),
                strict=True,
            ):
                trial = dict(
                    source=row["source"],
                    id=row["id"],
                    group=row.get("group_id", row["id"]),
                    question=name,
                    target=y,
                    direct=p,
                    balanced=q,
                )
                print(json.dumps(trial, allow_nan=False), file=out, flush=True)
            if i % 20 == 0:
                print(row["source"], i + 1, "/", len(rows), flush=True)


def summarize(items, options, other="balanced"):
    if not items:
        raise ValueError("Empty source")
    methods = ("direct", other)
    groups = defaultdict(list)
    for trial in items:
        for name in ("target", *methods):
            p = np.asarray(trial[name], dtype=float)
            if p.shape != (len(options),) or (p < 0).any() or not np.isclose(p.sum(), 1):
                raise ValueError(f"Invalid {name} distribution")
        y = np.argmax(trial["target"])
        if trial["target"][y] != 1:
            raise ValueError("Expected a single correct answer")
        groups[trial["group"]].append([int(np.argmax(trial[k]) == y) for k in methods])

    def interval(fn):
        return grouped_interval({k: [fn(a, b) for a, b in vs] for k, vs in groups.items()})

    changes = [b - a for vs in groups.values() for a, b in vs]
    result = dict(
        groups=len(groups),
        uniform_accuracy=float(np.mean([1 / len(t["target"]) for t in items])),
        fixed=changes.count(1),
        broken=changes.count(-1),
        delta_ci95=interval(lambda a, b: b - a),
    )
    for key in methods:
        result[key] = metrics([(t[key], t["target"]) for t in items])
        result[key]["ci95"] = interval(lambda a, b, key=key: a if key == "direct" else b)
        counts = np.bincount([np.argmax(t[key]) for t in items], minlength=len(options))
        result[key]["predicted"] = dict(zip(options, counts.tolist(), strict=True))
    return result


def compare_views(before, after):
    """Compare direct answers on two encodings of the same labeled items."""
    index = {r["id"]: r for r in after}
    if len(index) != len(before) or len(index) != len(after):
        raise ValueError("Unmatched views")
    deltas = defaultdict(list)
    for row in before:
        other = index.get(row["id"])
        if not other or any(row[k] != other[k] for k in ("target", "group", "question")):
            raise ValueError("Unmatched views")
        y = np.argmax(row["target"])
        deltas[row["group"]].append(
            int(np.argmax(other["direct"]) == y) - int(np.argmax(row["direct"]) == y)
        )
    changes = [v for values in deltas.values() for v in values]
    return dict(
        before=before[0]["source"],
        after=after[0]["source"],
        fixed=changes.count(1),
        broken=changes.count(-1),
        delta_ci95=grouped_interval(deltas),
    )


def report(cache, output, panels):
    result = {
        "checkpoint": CHECKPOINT,
        "revision": REVISION,
        "weights_sha256": WEIGHTS,
        "panels": {},
    }
    for name in panels:
        root = cache / name
        rows = json.loads((root / "rows.json").read_text())
        expected = [(r["source"], r["id"], k) for r in rows for k in r["questions"]]
        items = [json.loads(line) for line in (root / "scores.jsonl").read_text().splitlines()]
        if (
            not expected
            or len(set(expected)) != len(expected)
            or [(i["source"], i["id"], i["question"]) for i in items] != expected
        ):
            raise ValueError(f"Missing or mismatched predictions for {name}")
        sources = defaultdict(list)
        options = {}
        expanded = (r for r in rows for _ in r["questions"])
        for trial, row in zip(items, expanded, strict=True):
            q = row["questions"][trial["question"]]
            labels = sorted(q["criteria"])
            if options.setdefault(row["source"], labels) != labels:
                raise ValueError("Inconsistent options within source")
            if trial["group"] != row.get("group_id", row["id"]) or trial["target"] != [
                float(k == q["label"]) for k in labels
            ]:
                raise ValueError("Target or group mismatch")
            sources[trial["source"]].append(trial)
        result["panels"][name] = dict(
            requests=len(rows),
            manifest_sha256=fingerprint(rows),
            sources={k: summarize(v, options[k]) for k, v in sources.items()},
        )
        if name in ("events", "documents"):
            if len({tuple(labels) for labels in options.values()}) != 1:
                raise ValueError("Unmatched options")
            result["panels"][name]["direct_by_format"] = [
                compare_views(a, b) for a, b in combinations(sources.values(), 2)
            ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/zero-shot"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=PANELS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        model = load_model(args.model_path)
        for name in args.panels:
            root = args.cache / name
            rows = importlib.import_module("fresh_" + name).build(root)
            (root / "rows.json").write_text(json.dumps(rows))
            predict(model, root, rows, root / "scores.jsonl")
    report(args.cache, args.out, args.panels)


if __name__ == "__main__":
    main()
