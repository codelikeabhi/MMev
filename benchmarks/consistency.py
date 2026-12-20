"""Paired audit of two local MMev checkpoints on the same inputs."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import document_panel
import numpy as np
import reasoning_panel
import torch
from flagship import compare_predictions
from flagship_data import actions, environment, paper_cases, test_images

from mmev import MMev
from mmev.checkpoint import BACKBONE_FILES, HEAD, PackedCheckpoint
from mmev.evaluation import distributions, metrics


def cases(root, panel):
    if panel in ("documents", "confirmation"):
        yield from document_panel.cases(root, confirmation=panel == "confirmation")
        return
    if panel == "reasoning":
        yield from reasoning_panel.cases(root)
        return
    if panel == "media":
        batches = (
            test_images(root, audit=True),
            environment(root, test=True),
            actions(root, audit=True),
        )
    elif panel == "previous":
        batches = (paper_cases(root, confirm=True, extra=True), paper_cases(root, transfer=True))
    else:
        raise ValueError("Unknown panel")
    for batch in batches:
        for item in batch:
            source = item.source if panel == "media" else item.split + "-" + item.source
            yield source, item.group, item.example


def compare(rows, predict, subsets):
    """Keep the complete file together in resampling, even if it has multiple questions."""
    groups, sources, targets, probs = [], [], [], [[], []]
    checks = {}
    ledger = hashlib.sha256()
    requests = set()
    changed = 0
    max_diff = 0.0
    for index, (source, group, ex) in enumerate(rows, 1):
        digest = hashlib.sha256(ex.request.model_dump_json().encode()).digest()
        if digest in requests:
            raise ValueError("Repeated request")
        requests.add(digest)
        ledger.update(digest)
        a, b = predict(ex.request)
        for key, (_, pa, y), (_, pb, _) in zip(
            ex.request.questions, distributions(ex, a), distributions(ex, b), strict=True
        ):
            if 1.0 not in y:
                raise ValueError("Expected a single correct option")
            sources.append(source)
            groups.append(group)
            targets.append(y)
            probs[0].append(pa)
            probs[1].append(pb)
            gap = max(abs(x - z) for x, z in zip(pa, pb, strict=True))
            changed += int(gap > 1e-5)
            max_diff = max(max_diff, gap)
            if source == "pdf-agnews":
                tag = "topic" if key == "topic" else "binary"
                checks.setdefault(tag, []).append(len(groups) - 1)
        if index % 50 == 0:
            print(index, flush=True)
    if set(sources) != {s for sub in subsets.values() for s in sub}:
        raise ValueError("Unexpected panel sources")
    width = max(map(len, targets))
    panel = SimpleNamespace(
        source=sources,
        group=groups,
        y=torch.tensor([y.index(1.0) for y in targets]),
        mask=torch.arange(width)[None] >= torch.tensor(list(map(len, targets)))[:, None],
    )
    arrays = [np.array([p + [0.0] * (width - len(p)) for p in view]) for view in probs]
    report = compare_predictions(panel, *arrays, subsets=subsets)
    if checks:
        report["news_breakdown"] = {
            key: {
                tag: metrics([(probs[i][j], targets[j]) for j in indices])
                for i, tag in enumerate(("baseline", "fitted"))
            }
            for key, indices in checks.items()
        }
    return dict(
        requests=len(requests),
        ordered_request_sha256=ledger.hexdigest(),
        changed_distributions=changed,
        max_abs_delta=max_diff,
        **report,
    )


SUBSETS = {
    "confirmation": {"all_documents": ["pdf-agnews", "pdf-sst5", "pdf-trec"]},
    "documents": {"all_documents": ["pdf-agnews", "pdf-sst5", "pdf-trec"]},
    "previous": {
        k: [k + "-pdf-kev-" + src for src in ("agnews", "sst5", "trec")]
        for k in ("audit", "transfer")
    },
    "reasoning": {"all_reasoning": ["aqua", "logiqa", "arc"]},
    "media": {"media": ["cifar10", "ESC-10", "UCF101"]},
}


def run(root, reference, candidate, output, panels):
    output.mkdir(parents=True, exist_ok=True)
    if any((output / (panel + ".json")).exists() for panel in panels):
        raise FileExistsError("Choose a new report path")
    before, after = (PackedCheckpoint.read(folder) for folder in (reference, candidate))
    if any(before.files[k] != after.files[k] for k in BACKBONE_FILES):
        raise ValueError("Expected one frozen backbone")
    model = MMev.from_pretrained(candidate)
    new = model.head
    old = deepcopy(new)
    old.load(reference / HEAD)

    def identities():
        ids = []
        for head in (old, new):
            model.head = head
            ids.append(model.info()["head_sha256"])
        if ids[0] == ids[1]:
            raise ValueError("Expected distinct decision weights")
        return ids

    def predict(req):
        model.head = old
        a = model.predict(req)
        model.head = new
        return a, model.predict(req)

    ids = identities()
    for panel in panels:
        print(panel, flush=True)
        report = compare(cases(root, panel), predict, SUBSETS[panel])
        if identities() != ids:
            raise ValueError("Checkpoint changed")
        report.update(heads=ids, backbone=before.files["model.safetensors"])
        with (output / (panel + ".json")).open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2, allow_nan=False)
            file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panels", nargs="+", choices=list(SUBSETS), default=list(SUBSETS))
    args = parser.parse_args()
    run(args.data, args.reference, args.candidate, args.output, args.panels)
