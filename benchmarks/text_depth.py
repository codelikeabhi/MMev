"""Test task-specific frozen BERT prefixes on three external classification datasets."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

from mmev import BertTextEncoder, Choice, fit_text
from mmev.evaluation import metrics
from mmev.text import BGE, BGE_REVISION

DATA = {
    "trec": (
        "https://cogcomp.seas.upenn.edu/Data/QA/QC/",
        (
            (
                "train_5500.label",
                "9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3",
            ),
            ("TREC_10.label", "033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e"),
        ),
    ),
    "ag_news": (
        "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/",
        (
            (
                "ag_news-train.parquet",
                "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
            ),
            (
                "ag_news-test.parquet",
                "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
            ),
        ),
    ),
    "dbpedia_14": (
        "https://huggingface.co/datasets/fancyzhx/dbpedia_14/resolve/9abd46cf7fc8b4c64290f26993c540b92aa145ac/dbpedia_14/",
        (
            (
                "dbpedia_14-train.parquet",
                "0640e4664a99cc94c47db1d7b2e01c14455d5bbecb8183ad1f93bde59f3f28ee",
            ),
            (
                "dbpedia_14-test.parquet",
                "05fed41640e97f93ffd442757f6a84170348cf0c7500ecbda9e95ddcd928c631",
            ),
        ),
    ),
}
TASKS = {
    "ag_news": "What is the news topic?",
    "trec": "What answer type does the question request?",
    "dbpedia_14": "What type of entity does this passage describe?",
}
SEED = 2026


def read(name, cache, test):
    base, files = DATA[name]
    filename, checksum = files[int(test)]
    path = cache / filename
    if not path.exists():
        remote = (
            filename
            if name == "trec"
            else filename.split("-")[1].split(".")[0] + "-00000-of-00001.parquet?download=true"
        )
        with urlopen(base + remote, timeout=180) as f:
            raw = f.read(128 * 1024 * 1024)
        if hashlib.sha256(raw).hexdigest() != checksum:
            raise ValueError("Unexpected download")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    with path.open("rb") as fp:
        if hashlib.file_digest(fp, "sha256").hexdigest() != checksum:
            raise ValueError(f"Unexpected dataset at {path}")
    if name == "trec":
        names = dict(
            ABBR="Abbreviation",
            DESC="Description",
            ENTY="Entity",
            HUM="Person",
            LOC="Location",
            NUM="Number",
        )
        rows = []
        for line in path.read_text(encoding="latin1").split("\n"):
            if line.strip():
                label, text = line.split(" ", 1)
                rows.append((text, names[label.split(":")[0]]))
        return rows
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    labels = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"]["names"]
    if not test:
        # Only materialize a fixed candidate pool. No class balancing.
        table = table.take(np.random.default_rng(SEED).permutation(len(table))[:6000])
    return [
        (r.get("text") or r["title"] + " " + r["content"], labels[r["label"]])
        for r in table.to_pylist()
    ]


def key_batches(encoder, rows):
    for i in range(0, len(rows), 512):
        batch = rows[i : i + 512]
        ids = encoder.tokenizer(
            [t for t, _ in batch], truncation=True, max_length=encoder.max_length
        )["input_ids"]
        for row, seq in zip(batch, ids, strict=True):
            yield row, hashlib.sha256(np.asarray(seq, dtype="<i4").tobytes()).digest()


def splits(encoder, train, test):
    # Exclude repeated token sequences from fitting. Never drop an official test item.
    test_ids = [key for _, key in key_batches(encoder, test)]
    seen = set(test_ids)
    pool = []
    for row, key in key_batches(encoder, train):
        if key not in seen:
            seen.add(key)
            pool.append(row)
    np.random.default_rng(SEED).shuffle(pool)
    if len(pool) < 5000:
        raise ValueError("Insufficient distinct training examples")
    return pool[:3600], pool[3600:4600], pool[4600:5000], test_ids


def paired(a, b, ids):
    """Paired bootstrap, resampling duplicate test prompts together."""
    groups = {}
    for x, y, key in zip(a, b, ids, strict=True):
        if key not in groups:
            groups[key] = [0, 0]
        groups[key][0] += int(x) - int(y)
        groups[key][1] += 1
    values, count = np.unique(list(groups.values()), axis=0, return_counts=True)
    weights = np.random.default_rng(SEED).multinomial(len(groups), count / count.sum(), size=10000)
    delta, n = (weights @ values).T
    return dict(
        fixed=int((a & ~b).sum()),
        broken=int((b & ~a).sum()),
        groups=len(groups),
        delta=float(a.mean() - b.mean()),
        ci95=np.quantile(delta / n, [0.025, 0.975]).tolist(),
    )


def predict(model, rows):
    start = time.perf_counter()
    out = []
    for i in range(0, len(rows), 48):
        x = model.encoder.encode([t for t, _ in rows[i : i + 48]])
        out.append((model.head.logits(x).double() / model.temperature).softmax(1))
    return torch.cat(out).numpy(), time.perf_counter() - start


def evaluate(name, cache, out, settings):
    print(name, "preparing", flush=True)
    train, test = read(name, cache, False), read(name, cache, True)
    test.sort(key=lambda r: len(r[0]))
    encoder = BertTextEncoder(**settings)
    fit, valid, calib, ids = splits(encoder, train, test)
    q = Choice(instructions=TASKS[name], criteria={y: None for _, y in fit})
    keys = list(q.criteria)
    target = np.array([keys.index(y) for _, y in test])
    plan = fit_text(q, fit, valid, calib, **settings)
    print(name, plan.layers, plan.accuracies, flush=True)
    result = dict(
        model=BGE,
        revision=BGE_REVISION,
        device=str(encoder.device),
        seed=SEED,
        fit=len(fit),
        validation=len(valid),
        calibration=len(calib),
        validation_accuracy=plan.accuracies,
        layers=plan.layers,
        depth=encoder.depth,
        choices=keys,
        majority_accuracy=float(
            np.mean(target == np.bincount([keys.index(y) for _, y in fit]).argmax())
        ),
    )
    sample = [t for t, _ in test[:: max(1, len(test) // 32)][:32]]
    reference = encoder.encode(sample, probe=True)[:, plan.layers - 1]
    prefix = plan.selected.encoder.encode(sample)
    torch.testing.assert_close(reference, prefix, atol=1e-5, rtol=1e-4)
    result["parity_max_abs"] = float((reference - prefix).abs().max())
    wins = []
    for key, model in [("selected", plan.selected), ("full", plan.full)]:
        p, secs = predict(model, test)
        wins.append(p.argmax(1) == target)
        result[key] = dict(
            **metrics(list(zip(p, np.eye(len(keys))[target], strict=True))),
            seconds=secs,
            temperature=model.temperature,
        )
        print(name, key, result[key], flush=True)
    result["paired"] = paired(*wins, ids)
    plan.selected.save(out / f"{name}.safetensors")
    plan.full.save(out / f"{name}-full.safetensors")
    (out / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/text"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tasks", nargs="+", choices=DATA, default=list(DATA))
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(exist_ok=True, parents=True)
    for task in args.tasks:
        evaluate(task, args.cache, args.out, dict(model_path=args.model_path, device=args.device))


if __name__ == "__main__":
    main()
