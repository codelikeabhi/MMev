"""Study alternative, isolated views of one typed text question on Kev development data."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mmev import MMev
from mmev.benchmarks import _records, transfer_example
from mmev.review import WEIGHTS, branches, scores


def views(model, request):
    (question,) = request.questions.values()
    qs = branches(question)
    out = model.predict(
        request.model_copy(update={"questions": {str(i): v for i, v in enumerate(qs)}})
    )
    return scores(qs, [out.answers[str(i)] for i in range(len(qs))])


RULES = {
    "direct": [1, 0, 0, 0],
    "forward": [0, 1, 0, 0],
    "reverse": [0, 0, 1, 0],
    "verify": [0, 0, 0, 1],
    "orders": [1, 1, 1, 0],
    "equal": [1, 1, 1, 1],
    "direct_verify": [1, 0, 0, 1],
    "double_direct": WEIGHTS,
    "direct_reverse": [1, 0, 1, 0],
    "direct_forward": [1, 1, 0, 0],
}


def study(rows):
    report = {}
    for name, weights in RULES.items():
        correct = Counter()
        loss = []
        for src, array, label in rows:
            scores = np.average(array, axis=0, weights=weights)
            correct[src] += int(scores.argmax() == label)
            loss.append(float(np.logaddexp.reduce(scores) - scores[label]))
        report[name] = dict(
            correct=sum(correct.values()), by_source=dict(correct), nll=float(np.mean(loss))
        )

    def sweep(weights):
        grid = {}
        for temperature in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            losses = []
            for _, array, label in rows:
                z = np.average(array, axis=0, weights=weights) / temperature
                losses.append(float(np.logaddexp.reduce(z) - z[label]))
            grid[str(temperature)] = float(np.mean(losses))
        return grid

    return dict(
        counts=dict(Counter(r[0] for r in rows)),
        results=report,
        double_direct_nll=sweep(WEIGHTS),
        direct_nll=sweep(RULES["direct"]),
    )


def development(root, model):
    counts = Counter()
    for row in _records("kev-transfer-dev", root / "bench"):
        ex = transfer_example(row)
        (q,) = ex.request.questions.values()
        source = row["_meta"]["source"] + "/" + q.type
        if counts[source] >= 36:
            continue
        counts[source] += 1
        yield source, views(model, ex.request), next(iter(ex.targets.values())).index(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = MMev.from_pretrained(args.model_path)
    results = study(list(development(args.data, model)))
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
