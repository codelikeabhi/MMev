"""Add visual probes to a frozen MMev v2 model. No test or transfer records enter fitting."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from flagship_data import images, paper_cases

from mmev import MMev
from mmev.checkpoint import PackedCheckpoint, export_checkpoint
from mmev.packing import pack
from mmev.specialist import Ridge
from mmev.training import fit_temperature
from mmev.vision import VisionProbe, fingerprint, pool

# Selected on the training and development cohorts, before the new transfer audit.
# First component selects the question-conditioned features in addition to vision.
CONFIG = {
    "classify": (False, 48.0),
    "topic": (False, 12.0),
    "sentiment": (True, 48.0),
    "answer_type": (True, 12.0),
}


def sources(root):
    for name, builder in (("images", images), ("paper_cases", paper_cases)):
        for extra in (False, True):
            yield ("extra_" if extra else "") + name, builder(root, extra=extra)


@torch.no_grad()
def extract(model, item):
    model._trim_device_cache()
    request = item.example.request
    batch, ends, _ = pack(
        request, model.processor, model.backbone.config.text_config.sliding_window
    )
    pixels = batch["pixel_values"].to(model.device, dtype=model.backbone.dtype)
    positions = batch["image_position_ids"].to(model.device)
    if request.blocks[0].type == "image" and item.split == "train":
        raw = model.backbone.vision_tower(pixel_values=pixels, pixel_position_ids=positions)
        return pool(raw.last_hidden_state), None
    batch["pixel_values"] = pixels
    batch["attention_mask"] = {k: v.to(model.device) for k, v in batch["attention_mask"].items()}
    for name, tensor in batch.items():
        if isinstance(tensor, torch.Tensor):
            batch[name] = tensor.to(model.device)
    result = model.backbone(**batch, use_cache=False)
    hidden = result.last_hidden_state[0, ends.to(model.device)].float().cpu()
    return pool(result.image_outputs.last_hidden_state), hidden


def fit(root, original, representations, *, experimental_documents=False):
    """Train one classifier per vocabulary, keep the original logits as the prior."""
    groups = defaultdict(list)
    seen = {}
    for folder, items in sources(root):
        if not experimental_documents and folder.endswith("paper_cases"):
            continue
        for i, item in enumerate(items):
            if seen.setdefault(item.group, item.split) != item.split:
                raise ValueError("Group crosses fitting and validation splits")
            ex = item.example
            visual, hidden = representations(folder, i, item)
            for j, (name, q) in enumerate(ex.request.questions.items()):
                if name not in CONFIG:
                    continue
                joint, _ = CONFIG[name]
                x = torch.cat((visual, hidden[j])) if joint else visual
                z = None
                if item.split != "train":
                    z = 30 * torch.tanh((original[2 : 2 + len(q.criteria)] @ hidden[j]) / 30)
                key = fingerprint(ex.request.blocks[0].type, q)
                groups[name].append(
                    (item.split, key, x, ex.targets[name].index(1), z, list(q.criteria))
                )
    probes, report = [], {}
    for name, (_, strength) in CONFIG.items():
        if name != "classify" and not experimental_documents:
            continue
        rows = groups[name]
        if any(r[-1] != rows[0][-1] for r in rows):
            raise ValueError("Inconsistent class order")
        schemas = sorted({r[1] for r in rows if r[0] == "train"})
        train = [r for r in rows if r[0] == "train"]
        if len(train) != (1000 if name == "classify" else 128):
            raise ValueError("Incomplete training panel")
        head = Ridge.fit(
            torch.stack([r[2] for r in train]),
            torch.tensor([r[3] for r in train]),
            len(rows[0][-1]),
        )
        metrics = {"train": len(train), "strength": strength, "schemas": len(schemas)}
        for split in ("dev", "calibration"):
            selected = [r for r in rows if r[0] == split and r[1] in schemas]
            y = torch.tensor([r[3] for r in selected])
            baseline = torch.stack([r[4] for r in selected])
            fused = baseline + strength * head.logits(torch.stack([r[2] for r in selected]))
            metrics[split] = dict(
                matched=len(selected),
                original=int((baseline.argmax(1) == y).sum()),
                fitted=int((fused.argmax(1) == y).sum()),
            )
        # Cap temperature changes for small calibration sets.
        temp = fit_temperature(fused, y, beta_bounds=(0.5, 2.0))
        metrics["temperature"] = temp
        report[name] = metrics
        probes.append(
            VisionProbe(
                torch.tensor([list(s) for s in schemas], dtype=torch.uint8),
                **vars(head),
                strength=torch.tensor(strength),
                temperature=torch.tensor(temp),
            )
        )
    return probes, report


def train(root, parent, output, *, experimental_documents=False):
    bundle = PackedCheckpoint.read(parent)
    if bundle.format != "mmev-packed-v2" or bundle.files["model.safetensors"] != BACKBONE:
        raise ValueError("This recipe requires the frozen v2 candidate")
    model = MMev.from_pretrained(parent)
    # Container metadata ordering may differ between equivalent safetensors files.
    if model.info()["head_sha256"] != V2_HEAD:
        raise ValueError("Unexpected v2 weights")
    probes, report = fit(
        root,
        model.head.original,
        lambda folder, i, item: extract(model, item),
        experimental_documents=experimental_documents,
    )
    model.head.probes.extend(probes)
    export_checkpoint(
        parent,
        output,
        model.head,
        name=output.name,
        backbone=bundle.backbone,
        revision=bundle.revision,
    )
    stats = dict(
        v2_sha256=bundle.files["decision.safetensors"],
        probes=report,
        head_sha256=model.info()["head_sha256"],
    )
    (output / "training.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


V2_HEAD = "aade299d3124d3a15939cce732223ec72fc2cddcda87e36179eaf1949858c174"
BACKBONE = "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument(
        "--experimental-documents",
        action="store_true",
        help="Also fit the three document probes from the full research comparison",
    )
    args = parser.parse_args()
    train(
        args.data, args.model_path, args.output, experimental_documents=args.experimental_documents
    )
