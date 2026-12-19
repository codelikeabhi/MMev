"""Compare group-selected Gemma audio prefixes with fixed depths and general decisions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import fresh_motion
import fresh_sounds
import numpy as np
import spoken_test
import wildlife_confirm
import wildlife_test
from transfer import grouped_interval
from zero_shot import WEIGHTS, check_weights, fingerprint, load_model, predict

from mmev import SoundEncoder, fit_audio, fit_sound, load_audio, media
from mmev.evaluation import distributions, labeled, metrics
from mmev.media import decode
from mmev.model import CHECKPOINT, REVISION


def example(folder, row):
    (name,) = row["files"]
    return labeled(dict(input=[media(folder / name)], questions=row["questions"]))


def development(cache, task):
    if task == "wildlife":
        folder = cache / "sounds"
        rows = fresh_sounds.build(folder)
        expected = {
            r["observation"]: r["pcm"]
            for r in json.loads(wildlife_test.MANIFEST.read_text())["development"]
        }
        for row in rows:
            if wildlife_test._wave_hash(folder / row["files"][0]) != expected[int(row["id"])]:
                raise ValueError("Development waveform changed")
        folds = [i % 7 for i in range(len(rows))]
    else:
        folder = cache / "motion"
        rows = fresh_motion.audio(folder, training=True)
        folds = [r["group_id"] for r in rows]
    return folder, rows, folds


def check_separation(dev_root, dev, test_root, test):
    seen = set()
    for root, rows in [(dev_root, dev), (test_root, test)]:
        for r in rows:
            waveform = decode(example(root, r).request.blocks)[0]
            key = hashlib.sha256(waveform.tobytes()).digest()
            if key in seen:
                raise ValueError("Duplicate audio within or across splits")
            seen.add(key)


def compare(trials, labels):
    if not trials:
        raise ValueError("No test predictions")
    methods = ["direct", "balanced", "three", "full", "selected"]
    if "perch" in trials[0]:
        methods.extend(["yamnet", "perch"])
    results = {}
    y = np.array([r["target"] for r in trials])
    groups = [r["group"] for r in trials]

    def interval(values):
        by_group = defaultdict(list)
        for group, value in zip(groups, values, strict=True):
            by_group[group].append(int(value))
        return grouped_interval(by_group)

    truth = y.argmax(1)
    if (
        y.shape != (len(groups), len(labels))
        or len(set(Counter(truth).values())) != 1
        or len(set(truth)) != len(labels)
    ):
        raise ValueError("Expected a balanced test panel")
    wins = {}
    for key in methods:
        p = np.asarray([r[key] for r in trials])
        if p.shape != y.shape or (p < 0).any() or not np.allclose(p.sum(1), 1):
            raise ValueError(f"Invalid scores for {key}")
        top = p.argmax(1)
        correct = (top == truth).astype(int)
        wins[key] = correct
        accepted = p.max(1) >= 0.9
        results[key] = dict(
            **metrics(list(zip(p, y, strict=True))),
            ci95=interval(correct),
            predicted={k: int((top == i).sum()) for i, k in enumerate(labels)},
            correct_by_class={k: int(correct[truth == i].sum()) for i, k in enumerate(labels)},
            accepted_at_90=int(accepted.sum()),
            accepted_errors=int(((correct == 0) & accepted).sum()),
        )

    def paired(candidate):
        changes = {}
        for key in methods:
            if key == candidate:
                continue
            delta = wins[candidate] - wins[key]
            changes[key] = dict(
                fixed=int((delta == 1).sum()),
                broken=int((delta == -1).sum()),
                delta_ci95=interval(delta),
            )
        return changes

    report = dict(groups=len(set(groups)), methods=results, selected_minus=paired("selected"))
    if "perch" in methods:
        report["perch_minus"] = paired("perch")
    return report


def evaluate(models, rows, root, general):
    if not rows or len(rows) != len(general):
        raise ValueError("Incomplete general predictions")
    trials = []
    for row, prediction in zip(rows, general, strict=True):
        ex = example(root, row)
        if (
            any(prediction[k] != row[k] for k in ("source", "id"))
            or prediction["group"] != row["group_id"]
            or prediction["target"] != ex.targets["classify"]
            or prediction["question"] != "classify"
        ):
            raise ValueError("Test predictions do not match")
        trial = prediction.copy()
        for key, model in models.items():
            _, trial[key], _ = next(distributions(ex, model.predict(ex.request)))
        trials.append(trial)
    report = compare(trials, list(models["selected"].question.criteria))
    report.update(
        manifest_sha256=fingerprint(rows),
        audio_parameters={
            k: m.encoder.parameters for k, m in models.items() if hasattr(m.encoder, "parameters")
        },
    )
    return report


def fit_task(task, cache, path, heads=None, *, perch_path=None, yamnet_path=None):
    root, rows, folds = development(cache, task)

    def examples():
        return ((fold, example(root, row)) for fold, row in zip(folds, rows, strict=True))

    plan = fit_audio(examples(), controls=(3, 12), model_path=path)
    result = plan.report()
    result["development_sha256"] = fingerprint([rows, folds])
    models = {"three": plan.controls[3], "full": plan.controls[12], "selected": plan.selected}
    directories = {"selected": path}
    if task == "wildlife":
        for name, folder in [("yamnet", yamnet_path), ("perch", perch_path)]:
            encoder = SoundEncoder(name, model_path=folder)
            ref = fit_sound(encoder, examples())
            models[name] = ref.selected
            directories[name] = folder
            result[name] = dict(correct=ref.correct_by_layer[0], model=ref.selected.info())
    if heads:
        for key, folder in directories.items():
            file = heads / ((task if key == "selected" else key) + ".safetensors")
            models[key].save(file)
            loaded = load_audio(file, model_path=folder)
            if loaded.info() != models[key].info():
                raise ValueError("Saved specialist differs from the fitted specialist")
            models[key] = loaded
    return models, result, root, rows


def panels(task, cache):
    if task == "wildlife":
        builders = [wildlife_test.build, wildlife_confirm.build]
    else:
        builders = [spoken_test.build, spoken_test.build_confirmation]
    for split, builder in zip(["test", "confirmation"], builders, strict=True):
        folder = cache / task / split
        yield split, folder, builder(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache/audio-transfer"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--perch-path", type=Path)
    parser.add_argument("--yamnet-path", type=Path)
    parser.add_argument(
        "--tasks", choices=["wildlife", "digits"], nargs="+", default=["wildlife", "digits"]
    )
    parser.add_argument("--heads", type=Path, help="Write the selected specialists to this folder")
    parser.add_argument(
        "--fit-only", action="store_true", help="Skip general inference and the test download"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.fit_only and not args.heads:
        parser.error("Choose --heads for --fit-only")
    names = set(args.tasks)
    if "wildlife" in names:
        names.update(["perch", "yamnet"])
    if args.heads and any((args.heads / (name + ".safetensors")).exists() for name in names):
        parser.error("Head already exists. Choose a new output directory.")
    report = dict(checkpoint=CHECKPOINT, revision=REVISION, weights_sha256=WEIGHTS, tasks={})
    # Score all general baselines in one session. Free the language model before
    # loading the specialist encoders, especially on unified-memory devices.
    tests = {}
    if args.fit_only:
        check_weights(args.model_path)
    else:
        model = load_model(args.model_path)
        for task in args.tasks:
            tests[task] = list(panels(task, args.cache))
            for _, folder, rows in tests[task]:
                predict(model, folder, rows, folder / "baseline.jsonl")
        del model
    for task in args.tasks:
        models, result, root, rows = fit_task(
            task,
            args.cache,
            args.model_path,
            args.heads,
            perch_path=args.perch_path,
            yamnet_path=args.yamnet_path,
        )
        print(task, "selected", models["selected"].encoder.layers, flush=True)
        for split, folder, test in tests.get(task, []):
            check_separation(root, rows, folder, test)
            general = [
                json.loads(line) for line in (folder / "baseline.jsonl").read_text().splitlines()
            ]
            result[split] = evaluate(models, test, folder, general)
        report["tasks"][task] = result
        del models
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
