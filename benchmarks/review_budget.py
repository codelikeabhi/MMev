"""Exploratory token budget test. Select a scoring path using input lengths alone."""

from collections import defaultdict

from competitors import SPLITS, winner
from consistency import SUBSETS, compare
from transformers import AutoProcessor

from mmev.benchmarks import _jev, _records
from mmev.evaluation import distributions, metrics
from mmev.packing import options
from mmev.review import E2B_TEMPERATURE, calibrate_text, plan, review


def run_budget(root, model_path, server, panels):
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    identity = server.info()
    usage = defaultdict(lambda: dict(questions=0, reviewed=0, direct_tokens=0, actual_tokens=0))

    def score(request, source, include_direct):
        standard, cost = plan(request, processor, window=1024)
        direct = server.predict(request) if include_direct or standard == cost else None
        if standard == cost:
            result = calibrate_text(request, direct, temperature=E2B_TEMPERATURE)
        else:
            result = review(request, server.predict, temperature=E2B_TEMPERATURE)
        if result.usage.total_input_tokens != cost:
            raise ValueError("Unexpected token count with this tokenizer")
        usage[source]["questions"] += 1
        usage[source]["direct_tokens"] += standard
        usage[source]["actual_tokens"] += cost
        usage[source]["reviewed"] += int(cost != standard)
        return direct, result

    tests = {}
    for name, rows in panels.items():
        tests[name] = compare(
            rows, lambda req, part=name: score(req, part, True), SUBSETS["reasoning"]
        )
    outcomes = []
    hard = defaultdict(list)
    by_split = {}
    for split in SPLITS:
        correct = []
        for row in _records("jev-" + split, root / "competitors"):
            ex = _jev(row)
            _, result = score(ex.request, split, False)
            kind, prob, target = next(distributions(ex, result))
            labels = ["no", "yes"] if kind == "noul" else options(ex.request.questions["q"])
            key = winner(row, dict(zip(labels, prob, strict=True)))
            correct.append(int(key == str(row["expected"])))
            outcomes.append((prob, target))
            if split == "hard":
                hard[row["family"]].append(correct[-1])
            if len(outcomes) % 25 == 0:
                print("budget", len(outcomes), flush=True)
        by_split[split] = sum(correct)
    if server.info() != identity:
        raise ValueError("Checkpoint changed")
    if len(outcomes) != 231:
        raise ValueError("Incomplete JevBench")
    return dict(
        head_sha256=identity["head_sha256"],
        usage=dict(usage),
        reasoning=tests,
        jevbench=dict(
            metrics=metrics(outcomes), correct=by_split, hard={k: sum(v) for k, v in hard.items()}
        ),
    )
