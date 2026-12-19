"""Evaluate a decision policy and compare matched predictions across model changes."""

import hashlib
import json
from collections import defaultdict
from http.client import HTTPConnection
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .evaluation import distributions, metrics
from .schema import Result


class LocalServer:
    """Run a labeled audit against a resident MMev without sending any labels."""

    def __init__(self, port):
        if not 1 <= port <= 65535:
            raise ValueError("Invalid server port")
        self.port = port
        self.identity = None

    def _call(self, path, request=None):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            data = request.model_dump_json().encode() if request else None
            conn.request(
                "POST" if request else "GET", path, data, {"Content-Type": "application/json"}
            )
            response = conn.getresponse()
            if response.status == 404 and request is None:
                return None  # MMev 0.1 predates model discovery.
            if response.status != 200:
                raise ValueError(f"Local server returned HTTP {response.status} for {path}")
            return json.loads(response.read())
        finally:
            conn.close()

    def info(self):
        response = self._call("/v1/models")
        if response is None:
            return {"id": "mmev", "backend": "legacy-server", "revision": "unknown"}
        data = response.get("data") if isinstance(response, dict) else None
        if not isinstance(data, list) or len(data) != 1 or not isinstance(data[0], dict):
            raise ValueError("Expected one resident model at /v1/models")
        return data[0]

    def predict(self, request):
        result = Result.model_validate(self._call("/v1/decisions", request))
        if self.identity and result.model != self.identity:
            raise ValueError("Server changed models during audit")
        self.identity = result.model
        return result


class Observation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    record: int = Field(ge=1)
    question: int = Field(ge=1)
    winner: int = Field(ge=0)
    confidence: float = Field(gt=0, le=1)


class Snapshot(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)
    version: Literal[1]
    dataset_sha256: str
    threshold: float = Field(ge=0, le=1)
    model: dict
    decisions: list[Observation] = Field(min_length=1)


def _compare(prior, current, labels, sizes):
    if (
        prior.dataset_sha256 != current.dataset_sha256
        or prior.threshold != current.threshold
        or len(prior.decisions) != len(current.decisions)
    ):
        raise ValueError("Comparison requires the same ordered cases, labels and threshold")
    changed = regressions = improvements = previous_errors = previous_accepted = 0
    new_errors = []
    for a, b, target, size in zip(prior.decisions, current.decisions, labels, sizes, strict=True):
        if (
            (a.record, a.question) != (b.record, b.question)
            or a.winner >= size
            or a.confidence < 1 / size - 1e-6
        ):
            raise ValueError("Invalid reference prediction")
        was_right = a.winner == target
        right = b.winner == target
        changed += a.winner != b.winner
        regressions += was_right and not right
        improvements += right and not was_right
        old_error = not was_right and a.confidence >= prior.threshold
        previous_accepted += a.confidence >= prior.threshold
        previous_errors += old_error
        if not old_error and not right and b.confidence >= current.threshold:
            new_errors.append(
                {
                    "record": b.record,
                    "question": b.question,
                    "previously_correct": was_right,
                    "old_confidence": a.confidence,
                    "confidence": b.confidence,
                }
            )
    return {
        "reference": prior.model,
        "changed_winners": changed,
        "regressions": regressions,
        "improvements": improvements,
        "previous_accepted": previous_accepted,
        "previous_accepted_errors": previous_errors,
        "new_accepted_errors": len(new_errors),
        "previously_correct": sum(row["previously_correct"] for row in new_errors),
        "locations": new_errors,
    }


def _pairs(groups, rows, labels):
    pairs = correct = flips = missed = unstable = 0
    for group in groups.values():
        if len(group) != 2:
            raise ValueError("Each pair_id requires exactly two records")
        (first, q1, start), (second, q2, end) = group
        if q1 != q2 or first == second:
            raise ValueError("Pairs require different inputs and identical ordered questions")
        for i in range(len(q1)):
            left, right = start + i, end + i
            a, b = rows[left].winner, rows[right].winner
            x, y = labels[left], labels[right]
            pairs += 1
            correct += a == x and b == y
            flips += x != y
            missed += x != y and a == b
            unstable += x == y and a != b
    return {
        "question_pairs": pairs,
        "both_correct": correct,
        "accuracy": correct / pairs if pairs else None,
        "expected_changes": flips,
        "missed_changes": missed,
        "unexpected_changes": unstable,
    }


def audit(model, examples, *, threshold=0.9, against=None):
    """Match the entire ordered input stream. Persist no raw inputs or question names."""
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between zero and one")
    prior = Snapshot.model_validate(against) if against is not None else None
    info = model.info()
    digest = hashlib.sha256()
    groups = defaultdict(list)
    rows, labels, sizes, scores = [], [], [], []
    accepted = errors = 0
    for record, example in enumerate(examples, 1):
        request = example.request
        digest.update(request.model_dump_json().encode())
        digest.update(json.dumps([example.targets, example.pair_id], allow_nan=False).encode())
        if example.pair_id is not None:
            evidence = hashlib.sha256(request.model_dump_json(include={"input"}).encode()).digest()
            groups[example.pair_id].append((evidence, list(request.questions.items()), len(rows)))
        try:
            result = model.predict(request)
        except ValueError as exc:
            raise ValueError(f"Record {record}: {exc}") from exc
        for question, (_, p, y) in enumerate(distributions(example, result), 1):
            winner = p.index(max(p))
            label = y.index(max(y))
            row = Observation(record=record, question=question, winner=winner, confidence=max(p))
            rows.append(row)
            labels.append(label)
            sizes.append(len(p))
            scores.append((p, y))
            if row.confidence >= threshold:
                accepted += 1
                errors += winner != label
    summary = metrics(scores)
    summary.update(
        accepted=accepted,
        review=len(rows) - accepted,
        coverage=accepted / len(rows),
        accepted_errors=errors,
        error_rate=errors / accepted if accepted else None,
    )
    snapshot = Snapshot(
        version=1,
        model=info,
        dataset_sha256=digest.hexdigest(),
        threshold=threshold,
        decisions=rows,
    )
    report = {**snapshot.model_dump(), "summary": summary, "pairs": _pairs(groups, rows, labels)}
    if prior is not None:
        report["comparison"] = _compare(prior, snapshot, labels, sizes)
    return report


def failures(
    report, *, max_new_errors=None, min_coverage=None, max_error_rate=None, min_pair_accuracy=None
):
    """Return violated limits. Undefined rates cannot satisfy a gate."""
    result = []
    if max_new_errors is not None:
        if max_new_errors < 0 or "comparison" not in report:
            raise ValueError("A nonnegative --max-new-errors requires --against")
        if report["comparison"]["new_accepted_errors"] > max_new_errors:
            result.append("max_new_errors")
    for key, actual, limit in (
        ("min_coverage", report["summary"]["coverage"], min_coverage),
        ("max_error_rate", report["summary"]["error_rate"], max_error_rate),
        ("min_pair_accuracy", report["pairs"]["accuracy"], min_pair_accuracy),
    ):
        if limit is None:
            continue
        if not 0 <= limit <= 1:
            raise ValueError(f"{key} must be between zero and one")
        if actual is None or (actual > limit if key.startswith("max") else actual < limit):
            result.append(key)
    return result
