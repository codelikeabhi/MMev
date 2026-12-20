"""Paired top-1 decisions on JevBench's pinned public items. Inference stays on localhost."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import UTC, datetime
from http.client import HTTPConnection
from pathlib import Path

import numpy as np

from mmev.audit import LocalServer
from mmev.benchmarks import JEV_REV, KEV_REV, SUITES, _jev, _records, pinned_data
from mmev.evaluation import distributions
from mmev.packing import options

SPLITS = ("easy", "original", "hard")
JEV_MODEL = "jev-1.13.0"
DECAGON_REV = "297fd7ec42fc98f6a480e2348e3f002f86ad409b"
DECAGON_DIGEST = "4c2264c0d469c419c778a0d05d90fda1203b831ef76764e372ed99909348ce2d"
DECAGON_DATA_REV = "51a8d73fa798aa337bb1b26abd10995c0ab847e9"
JEV_DIGEST = "c772b3b85809f483449ec2a6ae0272347371ed5f40f7faff8394ecf4ee22ae7c"
JEV_URL = (
    f"https://raw.githubusercontent.com/fstandhartinger/jevbench/{JEV_REV}/results/v1.2/"
    "jevbench-v1.2-per-task.json"
)
KEV_URL = f"https://raw.githubusercontent.com/jaredpalmer/kev/{KEV_REV}/runs/jevbench-public"
# Each pair pins the item outcomes and the release summary containing the dataset hash.
KEV_DIGESTS = {
    "kev-08b-r15": {
        "easy": (
            "9fd6ebf2587b2af58384491b44e09476162d9f5a380300ecb309b9d8c56044a3",
            "cdb786a7f1463a7deb7632ecea78a0f41ca0dd1d698218fd72904aa89fd1f570",
        ),
        "original": (
            "446c19a4de95c48504d8bb3b0cec44a852ba2c5aeda7d3e4411603de4ff659a1",
            "8a0804063a11d1c34ab010067e625a94a18e342afc21b6e9e045c8cc77f430cf",
        ),
        "hard": (
            "c50b3fbf12ecea1656352f984e081c1cdebe1f75740438ea349bfab33b640907",
            "48c7496fd5c09e92dc314deacabd96bbcc9f4649831bf6076d5a2590d0c96011",
        ),
    },
    "kev-4b-r10": {
        "easy": (
            "de9635dd897773b4306ea7c8a99c1316b46bb6dbe7d06d0c11799a476ef5c460",
            "deac504178bf62db5b4aa226cf3cc6c1cfab953e9704c9bcb4f4e40c516380fb",
        ),
        "original": (
            "68dc1603bffe3c876613d985343488a7b1899bc970a96bc8c7c27eaafc3195d6",
            "1fa883cf34178d6e69f6e39ba49632872108fd6c4b08238625539a25c1ece09c",
        ),
        "hard": (
            "30c9466e3fd1620bd168fee3bac800f59351efdf65841c847a16dd417b468a14",
            "ecafbfc78b1d5579fd49e19531c836a24159dada6679d5d20868c3e06e5357d7",
        ),
    },
}


def validate_ids(rows, outcomes):
    wanted = {row["id"] for row in rows}
    if not rows or len(wanted) != len(rows) or wanted != outcomes.keys():
        raise ValueError("Expected exactly one outcome per public item")


def winner(row, probabilities):
    labels = row["labels"]
    if (
        set(labels) != probabilities.keys()
        or any(type(p) not in (float, int) or not 0 <= p <= 1 for p in probabilities.values())
        or not math.isclose(sum(probabilities.values()), 1, abs_tol=0.001)
    ):
        raise ValueError("Invalid probabilities or mismatched options")
    # One tie convention for all outputs here, independent of dict order.
    return max(labels, key=probabilities.get)


def jev_reference(rows, artifact):
    """The publisher gives correctness flags for public tasks, not predictions."""
    tasks = artifact["tasks"]
    system = artifact["systems"][JEV_MODEL]
    published = system["public_tasks"]
    validate_ids(rows, published)
    metadata = {t["id"]: (t["topic"], t["type"]) for t in tasks if t["public"]}
    if (
        len(metadata) != len(tasks)
        or system["partial"]
        or metadata != {row["id"]: (row["family"], row["question"]["type"]) for row in rows}
    ):
        raise ValueError("JevBench tasks or coverage changed")
    if any(code not in {"c", "w"} for code, _ in published.values()):
        raise ValueError("Jev did not complete every public task")
    return {key: int(code == "c") for key, (code, _) in published.items()}


def kev_reference(rows, predictions, summary):
    # JevBench's dataset_hash hashes sorted canonical records with trailing newlines.
    lines = sorted(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows)
    canonical = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    if summary["dataset_hash"] != canonical or not summary["complete"]:
        raise ValueError("Kev dataset or coverage changed")
    records = {p["task_id"]: p for p in predictions}
    validate_ids(rows, records)
    if len(records) != len(predictions):
        raise ValueError("Duplicate Kev predictions")
    result = {}
    for row in rows:
        key = row["id"]
        p = records[key]
        pick = winner(row, p["probs"])
        right = pick == str(row["expected"])
        if not p["ok"] or not p["valid"] or pick != str(p["predicted"]) or right != p["correct"]:
            raise ValueError("Inconsistent Kev prediction")
        result[key] = int(right)
    if summary["n_valid"] != len(rows) or summary["n_correct"] != sum(result.values()):
        raise ValueError("Kev totals differ from published results")
    return result


def references(cache, splits):
    data = pinned_data("jevbench-v1.2-per-task", cache, JEV_URL, JEV_DIGEST)
    all_rows = [row for rows in splits.values() for row in rows]
    results = {JEV_MODEL: jev_reference(all_rows, json.loads(data))}
    for name, digests in KEV_DIGESTS.items():
        outcomes = {}
        for split, rows in splits.items():
            files = [
                pinned_data(
                    f"{name}-{Path(filename).stem}", cache, f"{KEV_URL}/{name}/{filename}", sha
                )
                for filename, sha in zip(
                    (split + ".jsonl", f"summary-{split}.json"), digests[split], strict=True
                )
            ]
            predictions = [json.loads(line) for line in files[0].splitlines()]
            outcomes.update(kev_reference(rows, predictions, json.loads(files[1])))
        results[name] = outcomes
    return results


def paired(rows, ours, other):
    """Group paraphrases together when resampling paired accuracy differences."""
    groups = defaultdict(list)
    for row in rows:
        key = row["id"]
        groups[row["group"] or key].append(ours[key] - other[key])
    values, counts = np.unique(
        [(sum(v), len(v)) for v in groups.values()], axis=0, return_counts=True
    )
    draws = np.random.default_rng(2026).multinomial(len(groups), counts / len(groups), size=10_000)
    deltas, sizes = (draws @ values).T
    diffs = [d for group in groups.values() for d in group]
    return {
        "correct": sum(other[r["id"]] for r in rows),
        "mmev_only_correct": diffs.count(1),
        "other_only_correct": diffs.count(-1),
        "accuracy_difference": sum(diffs) / len(rows),
        "difference_ci95": np.quantile(deltas / sizes, [0.025, 0.975]).tolist(),
    }


def summarize(splits, ours, others):
    rows = [r for part in splits.values() for r in part]
    for outcomes in (ours, *others.values()):
        validate_ids(rows, outcomes)
    return {
        split: {
            "questions": len(part),
            "groups": len({r["group"] or r["id"] for r in part}),
            "mmev_correct": sum(ours[r["id"]] for r in part),
            "comparisons": {k: paired(part, ours, v) for k, v in others.items()},
        }
        for split, part in {**splits, "public": rows}.items()
    }


def mmev_scores(rows, server):
    info = server.info()
    if not info.get("head_sha256") or not info.get("revision"):
        raise ValueError("Load one identifiable MMev checkpoint")
    scores = {}
    for row in rows:
        ex = _jev(row)
        kind, probabilities, _ = next(distributions(ex, server.predict(ex.request)))
        labels = ["no", "yes"] if kind == "noul" else options(ex.request.questions["q"])
        pick = winner(row, dict(zip(labels, probabilities, strict=True)))
        scores[row["id"]] = int(pick == str(row["expected"]))
    if server.info() != info:
        raise ValueError("MMev changed during benchmark")
    fields = ("id", "revision", "head_sha256", "backend", "device", "balance_choices", "max_tokens")
    return scores, {k: info.get(k) for k in fields}


def kev_request(port, path, body=None):
    conn = HTTPConnection("127.0.0.1", port, timeout=120)
    try:
        data = json.dumps(body, ensure_ascii=False).encode() if body else None
        conn.request("POST" if data else "GET", path, data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError(f"Local Kev server returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        conn.close()


def local_kev(rows, port):
    def identity():
        card = kev_request(port, "/v1/models")["models"][0]
        return {
            k: card[k]
            for k in ("run", "base", "backend", "dtype", "temperature", "truncate_states")
        }

    before = identity()
    if before["truncate_states"]:
        raise ValueError("Disable Kev state truncation")
    results = {}
    for row in rows:
        body = {"model": "kev-latest", "state": row["state"], "questions": {"q": row["question"]}}
        result = kev_request(port, "/v1/systemone", body)
        if (
            result["model"] != body["model"]
            or result.get("truncated")
            or result["answers"].keys() != {"q"}
        ):
            raise ValueError("Kev changed models, truncated evidence or changed questions")
        answer = result["answers"]["q"]
        if answer["type"] != row["question"]["type"]:
            raise ValueError("Wrong answer type")
        if answer["type"] == "noul":
            p = {"yes": answer["noul"], "no": 1 - answer["noul"]}
        else:
            p = answer["probabilities"]
        pick = winner(row, p)
        results[row["id"]] = int(pick == str(row["expected"]))
    if identity() != before:
        raise ValueError("Kev changed during benchmark")
    return results, before


DATASETS = {s: SUITES["jev-" + s][1] for s in SPLITS}


def google_reference(cache):
    """Verify Decagon's reported Gemini Decision 1 aggregate against its own dataset pin."""
    url = f"https://huggingface.co/decagon-ai/Decibel-30B-A3B-v0/raw/{DECAGON_REV}/README.md"
    card = pinned_data("decibel", cache, url, DECAGON_DIGEST).decode()
    for split, sha in DATASETS.items():
        source = f"https://raw.githubusercontent.com/fstandhartinger/jevbench/{DECAGON_DATA_REV}/datasets/public/{split}.jsonl"
        pinned_data("google-" + split, cache, source, sha)
    table = card.split("JevBench public snapshot (231)", 1)[1]
    score = table.split("| Gemini Decision 1 |", 1)[1].split("|")[1]
    return {
        "publisher": "Decagon",
        "model": "Gemini Decision 1",
        "source": url,
        "source_sha256": DECAGON_DIGEST,
        "dataset_revision": DECAGON_DATA_REV,
        "questions": 231,
        "reported_accuracy_percent": float(score),
    }


def compare(cache, splits, records):
    identities = {}
    outcomes = {}
    for record in records:
        name = record["provider"]
        if name not in {"mmev", "kev_local"} or name in outcomes:
            raise ValueError("Unknown or repeated provider")
        if record["datasets"] != DATASETS or any(
            type(v) is not int or v not in (0, 1) for v in record["correct"].values()
        ):
            raise ValueError("Dataset or score mismatch")
        identities[name] = {
            "identity": record["identity"],
            "completed_utc": record["completed_utc"],
        }
        outcomes[name] = record["correct"]
    if "mmev" not in outcomes:
        raise ValueError("Include MMev results")
    ours = outcomes.pop("mmev")
    outcomes.update(references(cache, splits))
    hard = defaultdict(list)
    for row in splits["hard"]:
        hard[row["family"]].append(row["id"])
    return {
        "datasets": DATASETS,
        "published": {
            "jevbench_revision": JEV_REV,
            "kev_revision": KEV_REV,
            "jev_sha256": JEV_DIGEST,
        },
        "aggregate_only": google_reference(cache),
        "live": identities,
        "published_only": ["jev", "google"],
        "accuracy": summarize(splits, ours, outcomes),
        "hard_by_family": {
            family: {
                "questions": len(ids),
                "correct": {
                    model: sum(values[key] for key in ids)
                    for model, values in {"mmev": ours, **outcomes}.items()
                },
            }
            for family, ids in sorted(hard.items())
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--mmev-port", type=int, help="Local MMev server")
    action.add_argument("--kev-port", type=int, help="Local kev.serve port")
    action.add_argument("--compare", nargs="+", type=Path, help="Saved per-item runs")
    p.add_argument("--cache", type=Path, default=Path(".cache/competitors"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a new output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    splits = {split: _records("jev-" + split, args.cache) for split in SPLITS}
    if args.compare:
        report = compare(args.cache, splits, [json.loads(f.read_bytes()) for f in args.compare])
        print(report["accuracy"]["public"])
    else:
        rows = [r for part in splits.values() for r in part]
        if args.kev_port is not None:
            name = "kev_local"
            scores, info = local_kev(rows, args.kev_port)
        else:
            name = "mmev"
            scores, info = mmev_scores(rows, LocalServer(args.mmev_port))
        validate_ids(rows, scores)
        report = {
            "datasets": DATASETS,
            "completed_utc": datetime.now(UTC).isoformat(),
            "provider": name,
            "identity": info,
            "correct": scores,
        }
        print(name, sum(scores.values()), "/", len(scores))
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
