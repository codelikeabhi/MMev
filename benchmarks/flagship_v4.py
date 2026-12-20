"""Train document classifiers on additional rendered training sentences."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import torch
from document_panel import KEV_SPLITS, _records, _strings
from flagship_data import Item, render_paper
from flagship_v3 import extract
from torch.nn import functional as F

from mmev import MMev
from mmev.benchmarks import KEV, pinned_data
from mmev.checkpoint import PackedCheckpoint, export_checkpoint
from mmev.evaluation import labeled
from mmev.specialist import Ridge
from mmev.training import fit_temperature
from mmev.vision import VisionProbe, fingerprint

CORE_HEAD = "ab72875571b2481089a138cc48cf29304970306e5806370445b5456c69f74bbb"


def training_rows(root):
    for family in ("trec", "sst5"):
        for body, label in _records(root, family, test=False):
            yield family, body, label


def group_id(body):
    return hashlib.sha256(re.sub(r"[^a-z0-9]", "", body.lower()).encode()).hexdigest()


def documents(root):
    cache = root / "external"
    templates = {}
    exclude = set()
    for split, sha in KEV_SPLITS.items():
        raw = pinned_data("decision-v2-" + split, cache, f"{KEV}/decision-v2/{split}.jsonl", sha)
        for line in raw.splitlines():
            row = json.loads(line)
            family = row["_meta"]["source"]
            if family not in {"sst5", "trec"}:
                continue
            exclude.update(group_id(t) for t in _strings(row["state"]))
            name, spec = next(iter(row["questions"].items()))
            if (
                split == "train"
                and row["_meta"]["variant"] == "clean"
                and isinstance(spec["instructions"], str)
            ):
                templates.setdefault(family, (name, spec))
    unique = {}
    for family, body, label in training_rows(root):
        group = group_id(body)
        if group not in exclude:
            unique.setdefault(group, (family, body, label))
    counts = {"trec": 0, "sst5": 0}
    for group, (family, body, label) in sorted(unique.items()):
        if counts[family] >= 928:
            continue
        name, spec = templates[family]
        ex = render_paper(labeled(dict(state=body, questions={name: dict(spec, label=label)})))
        if ex is None:
            continue
        i = counts[family]
        counts[family] += 1
        yield Item("dev" if i < 128 else "train", family, group, ex)
    if set(counts.values()) != {928}:
        raise ValueError("Incomplete document panel")


def choose_projection(visual, hidden, gold, train, baseline, schema):
    """Select the most predictive input on development data, without touching test panels."""
    dev = ~train
    target = gold[dev]

    def evaluate(logits):
        temp = fit_temperature(logits, target, beta_bounds=(0.1, 2))
        correct = (logits.argmax(1) == target).int()
        return dict(
            correct=int(correct.sum()),
            halves=[int(part.sum()) for part in correct.chunk(2)],
            nll=F.cross_entropy(logits / temp, target).item(),
            temperature=temp,
        )

    prior = evaluate(baseline)
    best = prior
    probe = None
    for mode, features in (
        ("joint", torch.cat([visual, hidden], 1)),
        ("question", hidden),
        ("visual", visual),
    ):
        ridge = Ridge.fit(features[train], gold[train], baseline.shape[1])
        residual = ridge.logits(features[dev])
        for strength in (6.0, 12.0, 24.0, 48.0, 72.0, 96.0):
            trial = evaluate(baseline + strength * residual)
            if (
                trial["correct"] < prior["correct"] + 3
                or trial["nll"] >= best["nll"]
                or any(a < b for a, b in zip(trial["halves"], prior["halves"], strict=True))
            ):
                continue
            best = dict(trial, mode=mode, strength=strength)
            probe = VisionProbe(
                torch.tensor([list(schema)], dtype=torch.uint8),
                **vars(ridge),
                strength=torch.tensor(strength),
                temperature=torch.tensor(trial["temperature"]),
                question_only=torch.tensor(True) if mode == "question" else None,
            )
    return probe, dict(
        training_counts=gold[train].bincount().tolist(),
        dev=len(target),
        baseline=prior,
        selected=best if probe else None,
    )


def fit(root, original, representations, *, experimental_sentiment=False):
    rows = {"trec": [], "sst5": []}
    seen = set()
    for item in documents(root):
        ex = item.example
        if item.group in seen:
            raise ValueError("Repeated sentence")
        seen.add(item.group)
        name, q = next(iter(ex.request.questions.items()))
        v, h = representations(item)
        rows[item.source].append(
            (
                v,
                h[0],
                ex.targets[name].index(1.0),
                item.split == "train",
                fingerprint("document", q),
                len(ex.targets[name]),
            )
        )
    probes = []
    metrics = {}
    for family, group in rows.items():
        v, h, y, tr, schemas, widths = zip(*group, strict=True)
        if len(set(schemas)) != 1 or sum(tr) != 800 or len(tr) != 928 or len(set(widths)) != 1:
            raise ValueError("Unexpected development groups")
        hidden = torch.stack(h)
        train = torch.tensor(tr)
        scores = F.linear(hidden[~train], original[2 : 2 + widths[0]])
        probe, metrics[family] = choose_projection(
            torch.stack(v), hidden, torch.tensor(y), train, 30 * (scores / 30).tanh(), schemas[0]
        )
        # The sentiment experiment lost accuracy on both earlier panels.
        enabled = probe is not None and (family == "trec" or experimental_sentiment)
        metrics[family]["enabled"] = enabled
        if enabled:
            probes.append(probe)
    return probes, metrics


def train(root, parent, output, *, experimental_sentiment=False):
    bundle = PackedCheckpoint.read(parent)
    model = MMev.from_pretrained(parent)
    if model.info()["head_sha256"] != CORE_HEAD:
        raise ValueError("Expected the v3 Core weights")
    probes, metrics = fit(
        root,
        model.head.original,
        lambda item: extract(model, item),
        experimental_sentiment=experimental_sentiment,
    )
    if not metrics["trec"]["enabled"]:
        raise ValueError("Question-type probe failed the development checks")
    model.head.probes.extend(probes)
    export_checkpoint(
        parent,
        output,
        model.head,
        name=output.name,
        backbone=bundle.backbone,
        revision=bundle.revision,
    )
    report = dict(parent_head=CORE_HEAD, documents=metrics, head_sha256=model.info()["head_sha256"])
    (output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument(
        "--experimental-sentiment",
        action="store_true",
        help="Also include the experimental review sentiment probe",
    )
    args = parser.parse_args()
    train(
        args.data, args.model_path, args.output, experimental_sentiment=args.experimental_sentiment
    )
