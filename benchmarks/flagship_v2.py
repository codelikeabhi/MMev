"""Fit a shared Gemma projection, select validated input combinations and add audio exits."""

import argparse
import json
from pathlib import Path

import torch
from flagship import DEVELOPMENT, PROCESSOR, encode, fit_weight, load_panels
from flagship_data import checked, environment, paper_cases, prepare, text_cases

from mmev import MMev, fit_audio, media
from mmev.checkpoint import export_checkpoint
from mmev.evaluation import labeled
from mmev.exits import AudioExit
from mmev.model import CHECKPOINT, REVISION
from mmev.support import Support
from mmev.training import fit_temperature

FOLDERS = DEVELOPMENT + ("extra_text_cases", "extra_paper_cases")


def audio_sets(root):
    import fresh_motion
    import wildlife_holdout
    import wildlife_test

    def example(folder, row):
        return labeled(dict(input=media(folder / row["files"][0]), questions=row["questions"]))

    folder = root / "fresh/motion"
    yield (
        "digits",
        [(r["group_id"], example(folder, r)) for r in fresh_motion.audio(folder, training=True)],
    )
    # Preserve source-recording boundaries. Fold five stays out of both fits.
    yield "events", [(x.split, x.example) for x in environment(root)]
    clips = []
    # Two historical standalone audio panels are now development data. Both
    # exclude every observer used in v1 confirmation and the new audit.
    for folder, mod in [
        (root / "wildlife/test", wildlife_test),
        (root / "audio-study/wildlife/holdout", wildlife_holdout),
    ]:
        for i, row in enumerate(mod.build(folder)):
            clips.append((i % 5, example(folder, row)))
    yield "wildlife", clips


def shared(panels, head):
    train, dev, cal = (panels[k] for k in ("train", "dev", "calibration"))
    if [len(p.y) for p in (train, dev, cal)] != [4740, 1332, 704]:
        raise ValueError("Incomplete v2 development data")
    original = head.original
    support = Support.fit(train.x, train.groups, train.schemas)
    active = torch.ones(32, dtype=torch.bool)
    base = dev.logits(original).argmax(1) == dev.y
    scores = {}
    best = None
    for strength in (0.1, 0.03, 0.01):
        w = fit_weight(train, original, strength)
        hits = dev.logits(w, original, support, active).argmax(1) == dev.y
        scores[str(strength)] = int(hits.sum())
        if best is None or int(hits.sum()) > best[0]:
            best = int(hits.sum()), strength, w, hits
    _, strength, weight, hits = best
    active.zero_()
    decisions = {}
    for kind in dev.modalities.unique().tolist():
        idx = dev.modalities == kind
        gain = int(hits[idx].sum() - base[idx].sum())
        # Avoid promoting marginal changes. The previous rendered-document
        # regression remains a veto, independent of the development score.
        active[kind] = (
            gain >= 3 and gain >= 0.02 * int(idx.sum()) and kind != Support.modality(["document"])
        )
        decisions[str(kind)] = dict(
            n=int(idx.sum()),
            base=int(base[idx].sum()),
            fitted=int(hits[idx].sum()),
            active=bool(active[kind]),
        )
    temperature = fit_temperature(cal.logits(weight, original, support, active), cal.y)
    with torch.no_grad():
        head.support = support
        head.active = active
        head.weight.copy_(weight)
        head.temperature.fill_(temperature)
    return dict(
        development_correct=scores, strength=strength, modalities=decisions, temperature=temperature
    )


def train(args):
    import flagship_data as data
    from zero_shot import check_weights

    root = args.data
    check_weights(args.model_path)
    for name, digest in PROCESSOR.items():
        checked(args.model_path / name, digest)
    if args.prepare:
        prepare(root, include_test=False)
    cache = root / "flagship/cache"
    model = MMev(model_path=args.model_path, backend="gemma", offline=True)
    if model.head.softcap != 30 or model.head.bias is not None:
        raise ValueError("Unexpected Gemma readout")
    for name in DEVELOPMENT:
        encode(model, getattr(data, name)(root), cache / name)
    for builder in (text_cases, paper_cases):
        encode(model, builder(root, extra=True), cache / ("extra_" + builder.__name__))
    panels, ledger = load_panels(cache, FOLDERS)
    report = dict(ledger=ledger, shared=shared(panels, model.head), audio={})
    for name, examples in audio_sets(root):
        plan = fit_audio(examples, model_path=args.model_path, offline=True)
        selected = plan.selected
        route = AudioExit(
            selected.question,
            selected.encoder.layers,
            **vars(selected.head),
            temperature=selected.temperature,
        )
        model.head.exits.append(route)
        report["audio"][name] = plan.report()
        print(name, plan.correct_by_layer, flush=True)
    export_checkpoint(
        args.model_path,
        args.output,
        model.head,
        name=args.output.name,
        backbone=CHECKPOINT,
        revision=REVISION,
    )
    report["head_sha256"] = model.info()["head_sha256"]
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    args = parser.parse_args()
    if args.output.exists() or (args.model_path / "mmev.json").exists():
        parser.error("Use an unmodified backbone and a new output path")
    report = train(args)
    (args.output / "training.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
