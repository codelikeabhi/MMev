"""Measure an engine under the same clean/variant split as Kev's transfer-v4 chart."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from mmev import MMev
from mmev.benchmarks import SUITES, _records, transfer_example
from mmev.evaluation import distributions, metrics
from mmev.mlx import calendar_fact, qwen_text
from mmev.training import fit_temperature


def grouped_interval(groups):
    sums, counts = np.unique(
        [(sum(v), len(v)) for v in groups.values()], axis=0, return_counts=True
    )
    w = np.random.default_rng(2026).multinomial(len(groups), counts / counts.sum(), size=10000)
    correct, total = (w @ sums).T
    return np.quantile(correct / total, [0.025, 0.975]).tolist()


def report(rows, predictions):
    categories = defaultdict(list)
    tasks = defaultdict(list)
    groups = defaultdict(list)
    for row, p in zip(rows, predictions, strict=True):
        ex = transfer_example(row)
        (y,) = ex.targets.values()
        (q,) = row["questions"].values()
        if len(p) != len(y) or not np.isclose(sum(p), 1, atol=1e-5) or min(p) < 0:
            raise ValueError("Invalid prediction")
        variant = row["_meta"]["variant"]
        categories[variant].append((p, y))
        if variant == "clean":
            tasks[q["src"]].append((p, y))
            groups[row["_meta"]["group_id"]].append(int(np.argmax(p) == np.argmax(y)))
    return dict(
        records=len(rows),
        groups=len(groups),
        clean_ci95=grouped_interval(groups),
        variants={k: metrics(v) for k, v in sorted(categories.items())},
        tasks={k: metrics(v) for k, v in sorted(tasks.items())},
    )


def compare(rows, raw, augmented):
    groups = defaultdict(list)
    changed = fixed = broken = 0
    for row, a, b in zip(rows, raw, augmented, strict=True):
        if row["_meta"]["variant"] != "clean":
            continue
        (y,) = transfer_example(row).targets.values()
        delta = int(np.argmax(b) == np.argmax(y)) - int(np.argmax(a) == np.argmax(y))
        changed += int(np.argmax(a) != np.argmax(b))
        fixed += int(delta == 1)
        broken += int(delta == -1)
        groups[row["_meta"]["group_id"]].append(delta)
    return dict(changed=changed, fixed=fixed, broken=broken, delta_ci95=grouped_interval(groups))


def evaluate(model, rows, calendar=False):
    for row in rows:
        ex = transfer_example(row)
        req = ex.request
        _, p, _ = next(distributions(ex, model.predict(req)))
        alt = p
        if calendar and (fact := calendar_fact(req.input)):
            enriched = req.model_copy(
                update={"input": req.input + "\n\nCalendar calculation: " + fact}
            )
            _, alt, _ = next(distributions(ex, model.predict(enriched)))
        yield p, alt


def summarize(suite, rows, outputs, calendar):
    raw, augmented = zip(*outputs, strict=True)
    result = dict(suite=suite, sha256=SUITES[suite][1], baseline=report(rows, raw))
    if calendar:
        result["calendar"] = report(rows, augmented)
        result["comparison"] = compare(rows, raw, augmented)
    return result


def calibrate(rows, outputs):
    """One temperature from development only. Pad variable choice sets with -inf."""
    scores, targets = [], []
    for row, (_, prediction) in zip(rows, outputs, strict=True):
        if row["_meta"]["variant"] == "clean":
            scores.append(torch.tensor(prediction, dtype=torch.float64).clamp_min(1e-30).log())
            targets.append(next(iter(transfer_example(row).targets.values())).index(1.0))
    logits = torch.nn.utils.rnn.pad_sequence(scores, batch_first=True, padding_value=-torch.inf)
    return fit_temperature(logits, torch.tensor(targets))


def rescale(p, temperature):
    v = np.maximum(p, 1e-30) ** (1 / temperature)
    return (v / v.sum()).tolist()


def paired_reports(engine, cache, output, predict):
    enhanced = engine == "qwen"
    scale = None
    for split in ("dev", "test"):
        suite = "kev-transfer-" + split
        rows = _records(suite, cache)
        outputs = list(predict(rows, split))
        result = summarize(suite, rows, outputs, enhanced)
        if split == "dev":
            scale = calibrate(rows, outputs)
        else:
            result["calibrated"] = report(rows, [rescale(b, scale) for _, b in outputs])
            result["temperature_from_development"] = scale
        (output / f"{engine}-{split}.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/transfer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--engine", choices=["gemma", "qwen"], required=True)
    args = parser.parse_args()
    enhanced = args.engine == "qwen"
    if enhanced:
        import mlx.core as mx

        mx.set_cache_limit(96 * 1024**2)

    model = qwen_text(args.model_path) if enhanced else MMev(model_path=args.model_path)
    args.out.mkdir(exist_ok=True, parents=True)
    paired_reports(
        args.engine, args.cache, args.out, lambda rows, split: evaluate(model, rows, enhanced)
    )


if __name__ == "__main__":
    main()
