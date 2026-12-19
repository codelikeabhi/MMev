"""Exploratory paired replay of five versus up to thirty seconds of wildlife audio."""

import argparse
import hashlib
import json
import wave
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import wildlife_confirm
import wildlife_test
from fresh_sounds import _clip, _download
from transfer import grouped_interval

from mmev import load_audio, media


def compare(model, folder, panel):
    # The builders validate both manifests and the five-second reference clips.
    panel.build(folder)
    manifest = json.loads(panel.MANIFEST.read_text())
    groups = manifest.get("test", manifest)
    if set(groups) != set(model.question.criteria):
        raise ValueError("Expected the wildlife classifier")
    short, long = Counter(), Counter()
    delta = {}
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "recording.wav"
        for label, observations in groups.items():
            for row in observations:
                original = _download(folder, row["sound"], row["original"])
                _clip(original, path, seconds=30)
                with wave.open(str(path), "rb") as wav:
                    if hashlib.sha256(wav.readframes(80000)).hexdigest() != row["pcm"]:
                        raise ValueError("The first five seconds changed")
                    windows = (wav.getnframes() + 79999) // 80000
                files = [(short, folder / (row["original"] + ".wav"), 1), (long, path, windows)]
                outcomes = []
                for counts, file, n in files:
                    answer = model.classify(media(file)).answers["class"]
                    correct = int(answer.choice == label)
                    outcomes.append(correct)
                    counts["recordings"] += 1
                    counts["windows"] += n
                    counts["correct"] += correct
                    counts[label] += correct
                    counts["accepted_at_90"] += int(answer.confidence >= 0.9)
                    counts["accepted_errors"] += int(answer.confidence >= 0.9 and not correct)
                delta[row["observer"]] = [outcomes[1] - outcomes[0]]
    return dict(
        five_seconds=short,
        up_to_thirty_seconds=long,
        fixed=sum(v == [1] for v in delta.values()),
        broken=sum(v == [-1] for v in delta.values()),
        delta_ci95=grouped_interval(delta),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/audio-transfer"))
    parser.add_argument("--perch-path", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    model = load_audio(args.head, model_path=args.perch_path)
    if getattr(model.encoder, "name", None) != "perch":
        parser.error("Use the Perch wildlife head")
    result = dict(head_sha256=model.info()["head_sha256"])
    for name, panel in [("test", wildlife_test), ("confirmation", wildlife_confirm)]:
        result[name] = compare(model, args.cache / "wildlife" / name, panel)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
