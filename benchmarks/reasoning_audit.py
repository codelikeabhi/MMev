"""Measure direct and reviewed decisions on the same text. Only aggregate metrics enter reports."""

import argparse
import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import reasoning_panel
from competitors import DATASETS, SPLITS, summarize, winner
from competitors import compare as competitors
from consistency import SUBSETS, compare

from mmev import MMev
from mmev.benchmarks import _jev, _records
from mmev.evaluation import distributions, metrics
from mmev.packing import options
from mmev.review import E2B_TEMPERATURE, review


def run(root, model, folder, kev=None):
    folder.mkdir(parents=True, exist_ok=False)
    info = model.info()
    tokens = [0, 0]

    def predict(req):
        a = model.predict(req)
        b = review(req, model.predict, temperature=E2B_TEMPERATURE)
        tokens[0] += a.usage.total_input_tokens
        tokens[1] += b.usage.total_input_tokens
        return a, b

    def save(name, data):
        with (folder / (name + ".json")).open("x", encoding="utf-8") as out:
            json.dump(data, out, indent=2, allow_nan=False)
            out.write("\n")

    def usage():
        return dict(
            head_sha256=info["head_sha256"],
            review_temperature=E2B_TEMPERATURE,
            direct_input_tokens=tokens[0],
            reviewed_input_tokens=tokens[1],
        )

    independent = compare(reasoning_panel.cases(root), predict, SUBSETS["reasoning"])
    save("reasoning", dict(**usage(), **independent))
    print("Independent", independent["all_reasoning"], flush=True)
    cache = root / "competitors"
    splits = {s: _records("jev-" + s, cache) for s in SPLITS}
    original, reviewed = {}, {}
    calibration = {"direct": [], "reviewed": []}
    by_family = defaultdict(list)
    tokens[:] = [0, 0]
    for split, rows in splits.items():
        for row in rows:
            ex = _jev(row)
            for results, result in zip((original, reviewed), predict(ex.request), strict=True):
                kind, p, target = next(distributions(ex, result))
                calibration["direct" if results is original else "reviewed"].append((p, target))
                labels = ["no", "yes"] if kind == "noul" else options(ex.request.questions["q"])
                key = winner(row, dict(zip(labels, p, strict=True)))
                results[row["id"]] = int(key == str(row["expected"]))
            if split == "hard":
                by_family[row["family"]].append(row["id"])
            if len(original) % 25 == 0:
                print("JevBench", len(original), flush=True)
    if info != model.info():
        raise ValueError("Checkpoint changed")
    save(
        "jevbench",
        dict(
            **usage(),
            metrics={mode: metrics(pairs) for mode, pairs in calibration.items()},
            scores=summarize(splits, reviewed, {"direct": original}),
            hard={
                k: dict(
                    questions=len(ids),
                    direct=sum(original[i] for i in ids),
                    reviewed=sum(reviewed[i] for i in ids),
                )
                for k, ids in sorted(by_family.items())
            },
        ),
    )
    for mode, scores in (("direct", original), ("reviewed", reviewed)):
        identity = {
            k: info[k]
            for k in (
                "id",
                "revision",
                "head_sha256",
                "backend",
                "device",
                "balance_choices",
                "max_tokens",
            )
        }
        records = [
            dict(
                provider="mmev",
                datasets=DATASETS,
                identity=dict(**identity, text_mode=mode),
                completed_utc=datetime.now(UTC).isoformat(),
                correct=scores,
            )
        ]
        if kev is not None:
            records.append(json.loads(kev.read_bytes()))
        report = competitors(cache, splits, records)
        save("paired-" + mode, report)
        print(mode, report["accuracy"]["public"]["mmev_correct"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kev", type=Path, help="Optional saved local Kev results")
    args = parser.parse_args()
    run(args.data, MMev.from_pretrained(args.model_path), args.output, args.kev)
