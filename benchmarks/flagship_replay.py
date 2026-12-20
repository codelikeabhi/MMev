"""Replay held-out requests against a resident checkpoint without loading a second backbone."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from mmev.audit import LocalServer
from mmev.evaluation import distributions


def digest(item):
    # Preserve question order. No labels, file paths or raw requests are saved.
    return hashlib.sha256(item.example.request.model_dump_json().encode()).hexdigest()


def save_reference(path, items, expected, model_info):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez(
            stream,
            requests=np.array([digest(item) for item in items]),
            probabilities=expected,
            head=model_info["head_sha256"],
            revision=model_info["revision"],
        )


def replay(server, items, expected, requests=None):
    worst = 0.0
    changed = n = count = 0
    for count, item in enumerate(items, 1):
        if requests is not None and (count > len(requests) or digest(item) != requests[count - 1]):
            raise ValueError("Replay inputs or question order changed")
        ex = item.example
        out = server.predict(ex.request)
        for _, p, _ in distributions(ex, out):
            if n >= len(expected) or len(p) > expected.shape[1] or expected[n, len(p) :].any():
                raise ValueError("Replay option counts differ")
            row = expected[n, : len(p)]
            worst = max(worst, float(np.max(abs(row - p))))
            changed += int(np.argmax(p) != np.argmax(row))
            n += 1
        if count % 100 == 0:
            print("API", count, n, changed, worst, flush=True)
    if not n or n != len(expected) or (requests is not None and count != len(requests)):
        raise ValueError("Incomplete API replay")
    return dict(
        requests=count, questions=n, changed_top_choices=changed, max_probability_delta=worst
    )


def verify(path, server, items):
    with np.load(path, allow_pickle=False) as data:
        identity = server.info()
        if (
            identity.get("head_sha256") != str(data["head"])
            or identity.get("revision") != str(data["revision"])
            or identity.get("balance_choices")
        ):
            raise ValueError("Load the exact checkpoint with choice balancing off")
        p = data["probabilities"]
        if p.ndim != 2 or not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(1), 1):
            raise ValueError("Invalid reference probabilities")
        result = replay(server, items, p, data["requests"])
    if server.info() != identity:
        raise ValueError("Running model changed during replay")
    return dict(head_sha256=identity["head_sha256"], **result)


if __name__ == "__main__":
    from release_audit import audit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    result = verify(args.reference, LocalServer(args.port), audit(args.data))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result)
    if result["changed_top_choices"] or result["max_probability_delta"] >= 1e-4:
        raise SystemExit("Serving predictions differ from the reference")
