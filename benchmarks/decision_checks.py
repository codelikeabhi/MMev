"""Compare local Qwen with and without policy interpretation or explicit tool requirements."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from transfer import calibrate, compare, report, rescale

from mmev.benchmarks import KEV, KEV_REV, SUITES, _records, pinned_data, transfer_example
from mmev.evaluation import distributions
from mmev.mlx import qwen_components
from mmev.packing import options
from mmev.policy import policy_probabilities
from mmev.routing import routing_context

POLICY_DEV = "kev-decision-v2-dev"
POLICY_TEST = "kev-decision-v2-test"
TOOL_DEV = "kev-devtools-dev"
EXTRA = {
    POLICY_DEV: (
        f"{KEV}/decision-v2/development.jsonl",
        "10e5a72102b844a167ade94c60cf4556cc63950b2ded17fb87bf96028cb557f1",
    ),
    POLICY_TEST: (
        f"{KEV}/decision-v2/test.jsonl",
        "cd7d129a84232e0c7a4e92b4840a6dfe14c8bb93c5d1904b526fa8c085325d2d",
    ),
    TOOL_DEV: (
        f"{KEV}/devtools-v1/development.jsonl",
        "3df3aa83890c43db65ac73b5bb6e4fbb1466362fc1a25dbd383d4d2edd0a1fe6",
    ),
}

JEV_REPORTS = {
    POLICY_DEV: ("decision-v2", "5a93ae03370fc845c21f7ce8e2a31cb75928f16af05c20ef2724afae0e2fecba"),
    TOOL_DEV: ("devtools-v1", "f71d032a2fda780aa5da0ae533eb41486f4872931623cb5abc6ce98f96e7d98a"),
}


def load_rows(suite, cache):
    if suite in EXTRA:
        data = pinned_data(suite, cache, *EXTRA[suite])
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
    else:
        rows = _records(suite, cache)
    if suite.startswith("kev-transfer-"):
        return rows
    source = "contrastive" if suite in (POLICY_DEV, POLICY_TEST) else "when2call"
    return [row for row in rows if row["_meta"]["source"] == source]


def jev_reference(suite, cache, tasks):
    """Match Kev's published Jev run to the same development file and clean task counts."""
    name, digest = JEV_REPORTS[suite]
    path = f"runs/jev-{name}/report.json"
    url = f"https://raw.githubusercontent.com/jaredpalmer/kev/{KEV_REV}/{path}"
    ref = json.loads(pinned_data(f"jev-{name}", cache, url, digest))
    manifest = json.loads(
        pinned_data(f"{name}-manifest", cache, f"{KEV}/{name}/manifest.json", ref["suite_sha256"])
    )
    if (
        ref["split"] != "development"
        or ref["provider"]["model"] != "typesafe-ai/jev"
        or manifest["files"]["development.jsonl"]["sha256"] != EXTRA[suite][1]
        or ref["coverage"]["rejected_records"]
        or ref["coverage"]["truncated_records"]
    ):
        raise ValueError("Mismatched Jev development reference")
    matched = {}
    for key, local in tasks.items():
        row = ref["tasks"][key]
        if row["n"] != local["questions"]:
            raise ValueError("Mismatched Jev task denominator")
        matched[key] = dict(
            questions=row["n"], correct=round(row["n"] * row["acc"]), brier=row["brier"]
        )
    n = sum(row["questions"] for row in matched.values())
    correct = sum(row["correct"] for row in matched.values())
    return dict(
        source=url,
        questions=n,
        correct=correct,
        accuracy=correct / n,
        brier=sum(row["brier"] * row["questions"] for row in matched.values()) / n,
        tasks=matched,
    )


def predict(rows, model, compiler=None):
    for row in rows:
        ex = transfer_example(row)
        req = ex.request
        _, base, _ = next(distributions(ex, model.predict(req)))
        if compiler is None:
            context = routing_context(**json.loads(req.input))
            other = req.model_copy(update={"input": context})
            _, guided, _ = next(distributions(ex, model.predict(other)))
            yield base, guided
        else:
            (question,) = req.questions.values()
            decision = compiler.resolve_parts([req.input], question)
            yield base, decision.key if decision else None


def label(row):
    ex = transfer_example(row)
    (question,) = ex.request.questions.values()
    (target,) = ex.targets.values()
    keys = options(question)
    return keys, keys[target.index(1.0)]


def fit_confidence(rows, winners):
    """Laplace-smoothed accuracy among clean development decisions using a rule."""
    covered = correct = 0
    for row, key in zip(rows, winners, strict=True):
        if key is not None and row["_meta"]["variant"] == "clean":
            covered += 1
            correct += int(key == label(row)[1])
    if correct * 2 <= covered:
        raise ValueError("Insufficient development evidence for the policy scorer")
    return (correct + 1) / (covered + 2)


def clean_inputs(rows):
    """Index unique requests exactly as given to the engine, without task or label metadata."""
    first = {}
    for i, row in enumerate(rows):
        if row["_meta"]["variant"] == "clean":
            prompt = transfer_example(row).request.model_dump_json()
            first.setdefault(prompt, i)
    return first


def paired(suite, rows, base, candidate):
    result = dict(
        suite=suite,
        sha256=(SUITES | EXTRA)[suite][1],
        baseline=report(rows, base),
        candidate=report(rows, candidate),
        comparison=compare(rows, base, candidate),
    )
    groups = defaultdict(list)
    for row, a, b in zip(rows, base, candidate, strict=True):
        if row["_meta"]["variant"] == "clean":
            keys, gold = label(row)
            groups[row["_meta"]["group_id"]].append(
                (keys[np.argmax(a)] == gold, keys[np.argmax(b)] == gold)
            )
    multiple = [g for g in groups.values() if len(g) > 1]
    if multiple:
        result["complete_groups"] = dict(
            groups=len(multiple),
            baseline=sum(all(a for a, _ in g) for g in multiple),
            candidate=sum(all(b for _, b in g) for g in multiple),
        )
    unique = list(clean_inputs(rows).values())
    if len(unique) < result["baseline"]["variants"]["clean"]["questions"]:
        distinct, a, b = ([items[i] for i in unique] for items in (rows, base, candidate))
        result["distinct_inputs"] = dict(
            baseline=report(distinct, a)["variants"]["clean"],
            candidate=report(distinct, b)["variants"]["clean"],
            comparison=compare(distinct, a, b),
        )
    return result


def policy_report(suite, rows, outputs, confidence=None, temperature=None):
    base, winners = zip(*outputs, strict=True)
    if confidence is None or temperature is None:
        if suite != "kev-transfer-dev":
            raise ValueError("Fit confidence and temperature on transfer development first")
        confidence = fit_confidence(rows, winners)
        temperature = calibrate(rows, [(None, p) for p in base])
    candidate = []
    covered = correct = 0
    for row, p, key in zip(rows, base, winners, strict=True):
        if key is None:
            candidate.append(p)
            continue
        keys, gold = label(row)
        candidate.append(policy_probabilities(keys, key, confidence))
        if row["_meta"]["variant"] == "clean":
            covered += 1
            correct += int(key == gold)
    result = paired(suite, rows, base, candidate)
    result.update(
        confidence_from_transfer_dev=confidence, clean_rules=covered, correct_rules=correct
    )
    result["temperature_from_transfer_dev"] = temperature
    scaled = [rescale(p, temperature) for p in base]
    combined = [
        a if key is None else b for a, b, key in zip(scaled, candidate, winners, strict=True)
    ]
    result["baseline_calibrated"] = report(rows, scaled)["variants"]["clean"]
    result["candidate_calibrated"] = report(rows, combined)["variants"]["clean"]
    return result


def tool_report(suite, rows, outputs, temperatures=None):
    base, candidate = zip(*outputs, strict=True)
    result = paired(suite, rows, base, candidate)
    if temperatures is None:
        if suite != TOOL_DEV:
            raise ValueError("Fit tool temperatures on tool development first")
        temperatures = [calibrate(rows, [(None, p) for p in ps]) for ps in (base, candidate)]
    result["temperatures_from_tool_dev"] = temperatures
    actions = defaultdict(lambda: dict(questions=0, baseline=0, candidate=0))
    for row, a, b in zip(rows, base, candidate, strict=True):
        keys, gold = label(row)
        actions[gold]["questions"] += 1
        actions[gold]["baseline"] += int(keys[np.argmax(a)] == gold)
        actions[gold]["candidate"] += int(keys[np.argmax(b)] == gold)
    result["correct_by_action"] = dict(sorted(actions.items()))
    for name, ps, scale in zip(
        ("baseline", "candidate"), (base, candidate), temperatures, strict=True
    ):
        scaled = [rescale(p, scale) for p in ps]
        result[name + "_calibrated"] = report(rows, scaled)["variants"]["clean"]
    return result


def run(cache, output, evaluate, *, tools):
    output.mkdir(exist_ok=True, parents=True)
    confidence = temperature = temperatures = None
    development = set()
    policies = [
        ("kev-transfer-dev", "policy-dev"),
        ("kev-transfer-test", "policy-test"),
        (POLICY_TEST, "contrastive-test"),
        (POLICY_DEV, "contrastive-dev"),
    ]
    actions = [(TOOL_DEV, "when2call-dev"), ("kev-devtools", "when2call-test")]
    for suite, name in actions if tools else policies:
        rows = load_rows(suite, cache)
        requests = clean_inputs(rows)
        if suite in ("kev-transfer-dev", TOOL_DEV):
            development = set(requests)
        elif development.intersection(requests):
            raise ValueError("Identical clean inputs on development and test")
        outputs = evaluate(suite, rows)
        if tools:
            result = tool_report(suite, rows, outputs, temperatures)
            temperatures = result["temperatures_from_tool_dev"]
        else:
            result = policy_report(suite, rows, outputs, confidence, temperature)
            confidence = result["confidence_from_transfer_dev"]
            temperature = result["temperature_from_transfer_dev"]
        if suite in JEV_REPORTS:
            result["jev_development"] = jev_reference(suite, cache, result["baseline"]["tasks"])
        (output / f"{name}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/transfer"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--track", choices=("policy", "tools", "all"), default="all")
    args = parser.parse_args()
    mx.set_cache_limit(128 * 1024**2)

    def measure(tools):
        model, compiler = qwen_components(args.model_path, calendar=not tools)

        def evaluate(suite, rows):
            return predict(rows, model, None if tools else compiler)

        run(args.cache, args.out, evaluate, tools=tools)

    if args.track in ("policy", "all"):
        measure(False)
    if args.track in ("tools", "all"):
        measure(True)


if __name__ == "__main__":
    main()
