"""Label handling and distribution metrics shared by evaluation and training."""

import json
import math
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .packing import options
from .schema import Choice, DecisionRequest, Noul, NoulAnswer, Score


@dataclass
class Example:
    request: DecisionRequest
    targets: dict[str, list[float]]

    def __post_init__(self):
        if self.targets.keys() != self.request.questions.keys():
            raise ValueError("Expected one target per question")
        for name, q in self.request.questions.items():
            values = self.targets[name]
            if (
                len(values) != len(options(q))
                or any(v < 0 for v in values)
                or not math.isclose(sum(values), 1.0, abs_tol=1e-5)
            ):
                raise ValueError(f"Invalid target distribution for {name}")


def labeled(record: dict) -> Example:
    """Remove labels before validation or tokenization, including Kev metadata."""
    questions = {}
    labels = {}
    for name, spec in record["questions"].items():
        question = spec.copy()
        question.pop("src", None)
        labels[name] = question.pop("label")
        questions[name] = question
    payload = {k: record[k] for k in ("input", "state") if k in record}
    request = DecisionRequest(**payload, questions=questions)
    targets = {}
    for name, q in request.questions.items():
        label = labels[name]
        keys = options(q)
        if isinstance(q, Noul) and type(label) is bool:
            index = int(label)
        elif isinstance(q, Choice) and label in keys:
            index = keys.index(label)
        elif isinstance(q, Score) and type(label) is int and 0 <= label < len(keys):
            index = label
        else:
            raise ValueError(f"Invalid {q.type} label for {name}")
        targets[name] = [float(i == index) for i in range(len(keys))]
    return Example(request, targets)


def dataset(path: Path):
    with path.open(encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield labeled(json.loads(line))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid example at {path}:{line_number}") from exc


def metrics(pairs):
    """Top-label calibration and proper scores over the entire answer distribution."""
    if not pairs:
        raise ValueError("Cannot evaluate an empty dataset")
    correct, confidence, nll, brier = [], [], [], []
    for prediction, target in pairs:
        p, y = np.array(prediction), np.array(target)
        correct.append(int(p.argmax() == y.argmax()))
        confidence.append(float(p.max()))
        nll.append(-float(y @ np.log(np.maximum(p, 1e-9))))
        brier.append(float(np.square(p - y).sum()))
    bins = np.minimum((np.array(confidence) * 10).astype(int), 9)
    gaps = np.bincount(bins, weights=np.subtract(confidence, correct))
    return {
        "questions": len(pairs),
        "correct": sum(correct),
        "accuracy": sum(correct) / len(pairs),
        "brier": float(np.mean(brier)),
        "nll": float(np.mean(nll)),
        "ece": float(abs(gaps).sum() / len(pairs)),
    }


def evaluate(model, examples: Iterable[Example], *, progress=None):
    by_type = defaultdict(list)
    times = []
    tokens = 0
    for example in examples:
        start = time.perf_counter()
        result = model.predict(example.request)
        times.append((time.perf_counter() - start) * 1000)
        tokens += result.usage.total_input_tokens
        for name, q in example.request.questions.items():
            answer = result.answers[name]
            p = (
                [1 - answer.noul, answer.noul]
                if isinstance(answer, NoulAnswer)
                else [answer.probabilities[k] for k in options(q)]
            )
            by_type[q.type].append((p, example.targets[name]))
        if progress:
            progress(len(times))
    return {
        "requests": len(times),
        "input_tokens": tokens,
        **metrics([pair for group in by_type.values() for pair in group]),
        "by_type": {key: metrics(group) for key, group in by_type.items()},
        "latency_ms": {"p50": float(np.median(times)), "p95": float(np.percentile(times, 95))},
    }
