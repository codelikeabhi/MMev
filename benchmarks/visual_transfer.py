"""Capture two local checkpoints separately, then compare on identical unseen visual groups."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from flagship import compare_predictions
from flagship_data import paper_cases, test_images
from flagship_replay import digest

from mmev.audit import LocalServer
from mmev.benchmarks import KEV, pinned_data
from mmev.evaluation import distributions
from mmev.schema import Result


def cases(root, earlier=False):
    """60 further test images per class and all three disjoint development families."""
    from fresh_vision import build

    if not (root / "fresh/vision/test.parquet").is_file():
        build(root / "fresh/vision")
    if earlier:
        yield from test_images(root, audit=True)
        yield from paper_cases(root, confirm=True, extra=True)
        return
    pinned_data(
        "decision-v2-development",
        root / "external",
        f"{KEV}/decision-v2/development.jsonl",
        "10e5a72102b844a167ade94c60cf4556cc63950b2ded17fb87bf96028cb557f1",
    )
    yield from test_images(root, transfer=True)
    yield from paper_cases(root, transfer=True)


def capture(root, server, folder, earlier=False):
    folder.mkdir(exist_ok=False, parents=True)
    identity = server.info()
    if identity["balance_choices"] or not identity["head_sha256"]:
        raise ValueError("Use a packed checkpoint without choice balancing")
    for i, item in enumerate(cases(root, earlier), 1):
        result = server.predict(item.example.request)
        row = dict(head=identity["head_sha256"], answer=result.model_dump(mode="json"))
        with (folder / (digest(item) + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(row, stream, allow_nan=False)
        if i % 50 == 0:
            print(i, flush=True)
    if server.info() != identity:
        raise ValueError("Running checkpoint changed during the audit")


def compare(items, folders, earlier=False):
    keys, source, groups, gold, widths = set(), [], [], [], []
    scores = [[], []]
    heads = [set(), set()]
    ledger = hashlib.sha256()
    seen = set()
    for item in items:
        ex = item.example
        key = digest(item)
        if key in keys or item.group in seen:
            raise ValueError("Repeated request or group")
        keys.add(key)
        seen.add(item.group)
        ledger.update(bytes.fromhex(key))
        for j, folder in enumerate(folders):
            row = json.loads((folder / (key + ".json")).read_bytes())
            heads[j].add(row["head"])
            for _, p, y in distributions(ex, Result.model_validate(row["answer"])):
                scores[j].append(p)
                if not j:
                    groups.append(item.group)
                    source.append(item.source)
                    widths.append(len(y))
                    gold.append(y.index(1.0))
    if any(len(head) != 1 for head in heads) or heads[0] == heads[1]:
        raise ValueError("Expected two distinct and consistent checkpoints")
    if any({p.stem for p in f.glob("*.json")} != keys for f in folders):
        raise ValueError("Snapshot keys differ from the frozen requests")
    n = 64 if earlier else 80
    if Counter(source) != {
        "cifar10": 200 if earlier else 600,
        "pdf-kev-agnews": 3 * n,
        "pdf-kev-sst5": n,
        "pdf-kev-trec": n,
    }:
        raise ValueError("Unexpected visual test counts")
    panel = SimpleNamespace(
        source=source,
        group=groups,
        y=torch.tensor(gold),
        mask=torch.arange(max(widths))[None] >= torch.tensor(widths)[:, None],
    )
    arrays = [np.array([p + [0.0] * (max(widths) - len(p)) for p in rows]) for rows in scores]
    metrics = compare_predictions(
        panel, *arrays, subsets={"rendered": sorted(set(source) - {"cifar10"})}
    )
    return dict(
        requests=len(keys),
        ordered_request_sha256=ledger.hexdigest(),
        heads=[next(iter(h)) for h in heads],
        **metrics,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument(
        "--earlier", action="store_true", help="Use the prior v2 panel as a regression check"
    )
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--port", type=int)
    mode.add_argument("--compare", type=Path, nargs=2, metavar=("BASE", "CANDIDATE"))
    args = parser.parse_args()
    if args.port is not None:
        capture(args.data, LocalServer(args.port), args.output, args.earlier)
    else:
        results = compare(cases(args.data, args.earlier), args.compare, args.earlier)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(results, out, allow_nan=False, indent=2)
            out.write("\n")
