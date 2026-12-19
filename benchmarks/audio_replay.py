"""Independently classify opaque filenames, then join labels and run a shuffle control."""

import argparse
import json
from pathlib import Path

import numpy as np
from audio_transfer import panels

from mmev import load_audio, media


def replay(model, rows, folder):
    # Only the file bytes cross the inference boundary. No benchmark requests.
    files = sorted(r["files"][0] for r in rows)
    if len(set(files)) != len(rows):
        raise ValueError("Expected unique recordings")
    predictions = [model.classify(media(folder / name)).answers["class"].choice for name in files]
    labels = {r["files"][0]: r["questions"]["classify"]["label"] for r in rows}
    truth = np.array([labels[name] for name in files])
    shuffled = np.random.default_rng(2026).permutation(truth)
    return dict(
        recordings=len(files),
        correct=int((predictions == truth).sum()),
        shuffled_correct=int((predictions == shuffled).sum()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heads", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/audio-transfer"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--perch-path", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = {}
    for task, head, path in [
        ("digits", "digits", args.model_path),
        ("wildlife", "perch", args.perch_path),
    ]:
        model = load_audio(args.heads / (head + ".safetensors"), model_path=path)
        report[task] = {
            split: replay(model, rows, folder) for split, folder, rows in panels(task, args.cache)
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
