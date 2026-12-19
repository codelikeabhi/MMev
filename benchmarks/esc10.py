"""Rebuild the ESC-10 specialist with an untouched source-disjoint fifth fold."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from mmev.audio import GemmaAudioEncoder, noise_augmentation, statistics
from mmev.benchmarks import ESC_REV, _records, _sound
from mmev.evaluation import metrics
from mmev.media import decode
from mmev.specialist import Ridge, Specialist, temperature

# Digest of the ordered concatenation of the 400 binary SHA-256 file digests.
DIGEST = "106e04ba55a408e253abfdf430d6412b238555e680db84df1538bf099bcf9d38"


def check_split(rows):
    if len(rows) != 400:
        raise ValueError("Incomplete ESC-10 metadata")
    seen = {}
    for row in rows:
        if seen.setdefault(row["src_file"], row["fold"]) != row["fold"]:
            raise ValueError("A source recording crosses folds")
    return len(seen)


def fit_folds(features, labels, folds):
    dev = folds != 5
    oof = torch.zeros((len(labels), 10))
    for fold in range(1, 5):
        train = dev & (folds != fold)
        readout = Ridge.fit(features[train], labels[train], 10)
        oof[folds == fold] = readout.logits(features[folds == fold])
    t = temperature(oof[dev], labels[dev])
    head = Ridge.fit(features[dev], labels[dev], 10)
    probs = (head.logits(features[~dev]).double() / t).softmax(1)
    targets = torch.eye(10)[labels[~dev]]
    return (
        head,
        t,
        probs,
        {
            "development_oof_correct": int((oof[dev].argmax(1) == labels[dev]).sum()),
            "temperature": t,
            "fold5": metrics(list(zip(probs.tolist(), targets.tolist(), strict=True))),
        },
    )


def paired_interval(changes, sources):
    groups = np.unique(sources)
    sums = np.array([[changes[sources == s].sum(), (sources == s).sum()] for s in groups])
    ids = np.random.default_rng(42).integers(0, len(sums), size=(10000, len(sums)))
    totals = sums[ids].sum(axis=1)
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]).tolist()


def run(args):
    from transformers import Gemma4AudioModel

    rows = _records("esc10", args.cache, esc_fold=None)
    n_sources = check_split(rows)
    criteria = {r["category"]: r["category"].replace("_", " ") for r in rows}
    classes = sorted(criteria)
    labels = torch.tensor([classes.index(r["category"]) for r in rows])
    folds = torch.tensor([int(r["fold"]) for r in rows])
    if not all(
        torch.equal(torch.bincount(labels[folds == f]), torch.full((10,), 8)) for f in range(1, 6)
    ):
        raise ValueError("Unexpected class counts")
    encoder = GemmaAudioEncoder(model_path=args.model_path, device=args.device)
    if args.ablations:
        from mmev.model import resolve_model

        source, settings, cfg, _, _, device = resolve_model(
            None, args.model_path, None, False, args.device
        )
        tower, info = Gemma4AudioModel.from_pretrained(
            source,
            config=cfg.audio_config,
            output_loading_info=True,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            **settings,
        )
        if info["missing_keys"]:
            raise ValueError("Incomplete tower")
        tower = tower.eval().to(device)
    digest = hashlib.sha256()
    vectors = {"prefix": []}
    augmented = []
    noisy = noise_augmentation()
    if args.ablations:
        vectors.update(mel=[], full=[])
    with torch.inference_mode():
        for i, row in enumerate(rows):
            example = _sound(row, criteria, args.cache)
            digest.update(hashlib.sha256((args.cache / row["filename"]).read_bytes()).digest())
            wav = decode(example.request.blocks)[0]
            vectors["prefix"].append(encoder(wav))
            if args.augmented_output and row["fold"] != "5":
                augmented.append(encoder(noisy(wav)))
            if args.ablations:
                batch = encoder.processor([wav], return_tensors="pt", sampling_rate=16000)
                frames, mask = batch.input_features, batch.input_features_mask
                output = tower(
                    frames.to(device, tower.dtype),
                    attention_mask=mask.to(device),
                    output_hidden_states=True,
                )
                valid = output.attention_mask.cpu()
                reference = statistics(output.hidden_states[3].cpu(), valid)
                torch.testing.assert_close(reference, vectors["prefix"][-1], rtol=0, atol=0)
                vectors["mel"].append(statistics(frames, mask))
                vectors["full"].append(statistics(output.last_hidden_state.cpu(), valid))
            if (i + 1) % 50 == 0:
                print(f"{i + 1} / 400 clips", file=sys.stderr, flush=True)
    if digest.hexdigest() != DIGEST:
        raise ValueError("The audio files differ from the pinned dataset")
    test = folds == 5
    sources = np.array([r["src_file"] for r in rows])[test.numpy()]
    report = {
        "dataset_revision": ESC_REV,
        "audio_digest": DIGEST,
        "source_recordings": n_sources,
        "development": 320,
        "test": 80,
        "test_sources": len(np.unique(sources)),
        "layers": encoder.layers,
        "encoder_parameters": encoder.parameters,
        "encoder_sha256": encoder.signature,
        "ridge": 0.1,
    }
    for name, items in vectors.items():
        x = torch.stack(items)
        head, t, probs, report[name] = fit_folds(x, labels, folds)
        correct = probs.argmax(1) == labels[test]
        if name == "prefix":
            specialist = Specialist(encoder, example.request.questions["sound"], head, t)
            primary = correct.int()
            accepted = probs.amax(1) >= 0.90
            report[name]["accepted_at_90"] = int(accepted.sum())
            report[name]["accepted_errors"] = int((accepted & ~correct).sum())
            report[name]["correct_by_class"] = {
                c: int(correct[labels[test] == i].sum()) for i, c in enumerate(classes)
            }
            shuffled = labels[~test][
                torch.randperm(320, generator=torch.Generator().manual_seed(42))
            ]
            control = Ridge.fit(x[~test], shuffled, 10).logits(x[test])
            report["shuffled_train_labels_correct"] = int((control.argmax(1) == labels[test]).sum())
        else:
            report[name]["prefix_minus_control_ci95"] = paired_interval(
                (primary - correct.int()).numpy(), sources
            )
    if args.output:
        specialist.save(args.output)
    if args.augmented_output:
        # An augmented example inherits its original's fold for calibration.
        x = torch.stack(vectors["prefix"] + augmented)
        head, t, _, report["augmented"] = fit_folds(
            x, torch.cat((labels, labels[~test])), torch.cat((folds, folds[~test]))
        )
        report["augmented"]["development"] = len(x) - int(test.sum())
        Specialist(encoder, specialist.question, head, t).save(args.augmented_output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path(".cache/mmev"))
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--augmented-output",
        type=Path,
        help="Also fit a head with one noisy copy per training clip",
    )
    parser.add_argument(
        "--ablations",
        action="store_true",
        help="Verify every vector against the full encoder and score both controls",
    )
    torch.set_num_threads(4)
    run(parser.parse_args())
