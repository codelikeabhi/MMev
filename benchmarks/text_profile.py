"""Reproduce the test-only depth chart without selecting any layer on test labels."""

import argparse
import json
from pathlib import Path

import torch
from text_depth import DATA, SEED, read, splits

from mmev import BertTextEncoder
from mmev.specialist import Ridge
from mmev.text import BGE_REVISION

REPORTS = Path(__file__).resolve().parents[1] / "results" / "v0.4.0"


def profile(encoder, task, cache):
    report = json.loads((REPORTS / f"{task}.json").read_text())
    if (
        report["revision"] != BGE_REVISION
        or report["seed"] != SEED
        or report["depth"] != encoder.depth
    ):
        raise ValueError("Profile must use the original experiment settings")
    test = sorted(read(task, cache, True), key=lambda r: len(r[0]))
    fit, _, _, _ = splits(encoder, read(task, cache, False), test)
    # Match fit_text's batches and label order. No validation or test data goes into fitting.
    fit.sort(key=lambda r: len(r[0]))
    labels = report["choices"]
    targets = torch.tensor([labels.index(y) for _, y in fit])
    x = torch.cat(
        [
            encoder.encode([t for t, _ in fit[i : i + 32]], probe=True)
            for i in range(0, len(fit), 32)
        ]
    )
    heads = [Ridge.fit(x[:, i], targets, len(labels)) for i in range(encoder.depth)]
    # A positive temperature cannot change the winning label. Stream the test examples once.
    correct = torch.zeros(encoder.depth, dtype=torch.int64)
    for i in range(0, len(test), 48):
        rows = test[i : i + 48]
        states = encoder.encode([t for t, _ in rows], probe=True)
        truth = torch.tensor([labels.index(y) for _, y in rows])
        for j, head in enumerate(heads):
            correct[j] += (head.logits(states[:, j]).argmax(1) == truth).sum()
    for key, depth in (("selected", report["layers"]), ("full", encoder.depth)):
        if (
            report[key]["questions"] != len(test)
            or report[key]["correct"] != correct[depth - 1].item()
        ):
            raise ValueError(f"{task} layer {depth} differs from the published test result")
    return dict(n=len(test), selected=report["layers"], correct=correct.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/text"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    encoder = BertTextEncoder(model_path=args.model_path)
    profiles = {}
    for task in DATA:
        profiles[task] = profile(encoder, task, args.cache)
        print(task, profiles[task], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(profiles, indent=2) + "\n")


if __name__ == "__main__":
    main()
