"""Compare canonical order with cyclic rotations. Report aggregate metrics only."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from mmev import Choice, MMev
from mmev.benchmarks import SUITES, VIS_REV, _records, benchmark
from mmev.evaluation import metrics
from mmev.ordering import average, predict_views, rotations


def interval(groups):
    """Paired percentile bootstrap, resampling whole image groups with replacement."""
    rows = np.asarray(list(groups.values()))
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(100):
        sampled = rows[rng.integers(0, len(rows), size=(100, len(rows)))].sum(axis=1)
        deltas.extend(sampled[:, 0] / sampled[:, 1])
    return np.quantile(deltas, [0.025, 0.975]).tolist()


def compare(model, suite, cache, split):
    raw, balanced = [], []
    groups = defaultdict(lambda: [0, 0])
    flips = gains = losses = views = tokens = 0
    rows = _records(suite, cache)
    if suite == "visual-image":
        ids = [r["assets"][0]["sha256"] for r in rows]
        pilot = {ids[i * len(ids) // 128] for i in range(128)}
    else:
        ids = list(range(len(rows)))
        if split != "all":
            raise ValueError("Use --split all outside visual-image")
    for i, ex in enumerate(benchmark(suite, cache)):
        if split != "all" and ((ids[i] in pilot) != (split == "pilot")):
            continue
        for name, q in ex.request.questions.items():
            if not isinstance(q, Choice):
                continue
            qs = {str(j): v for j, v in enumerate(rotations(q))}
            req = ex.request.model_copy(update={"questions": qs})
            result = predict_views(req, model.predict)
            answers = list(result.answers.values())
            tokens += result.usage.total_tokens
            views += len(answers)
            pooled = average(q, answers)
            flips += len({a.choice for a in answers}) > 1
            y = ex.targets[name]
            for answer, acc in [(answers[0], raw), (pooled, balanced)]:
                acc.append(([answer.probabilities[k] for k in q.criteria], y))
            expected = list(q.criteria)[y.index(max(y))]
            diff = int(pooled.choice == expected) - int(answers[0].choice == expected)
            gains += diff > 0
            losses += diff < 0
            groups[ids[i]][0] += diff
            groups[ids[i]][1] += 1
        if i % 100 == 0:
            print(i, len(raw), file=sys.stderr, flush=True)
    return dict(
        suite=suite,
        dataset_sha256=SUITES[suite][1],
        split=split,
        image_revision=VIS_REV if suite == "visual-image" else None,
        groups=len(groups),
        canonical=metrics(raw),
        balanced=metrics(balanced),
        changed_across_orders=flips,
        gains=gains,
        losses=losses,
        accuracy_delta_ci95=interval(groups),
        branches=views,
        packed_tokens=tokens,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/mmev"))
    parser.add_argument(
        "--suite", choices=["visual-image", "jev-original", "esc10"], default="visual-image"
    )
    parser.add_argument("--split", choices=["pilot", "validation", "all"], default="validation")
    args = parser.parse_args()
    engine = MMev(model_path=args.model_path)
    print(json.dumps(compare(engine, args.suite, args.cache, args.split), indent=2))
