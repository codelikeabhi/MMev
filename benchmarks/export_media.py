"""Prepare locally executed browser models for visual choices and sound classification."""

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import onnxruntime as ort
import torch
from esc10 import DIGEST, check_split, fit_folds
from export_browser import compact
from torch import nn
from transformers import CLIPModel

from mmev.benchmarks import _records, _sound
from mmev.media import decode

YAMNET = "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd"


def audio(source, cache, out):
    model = source / "yamnet.onnx"
    if hashlib.sha256(model.read_bytes()).hexdigest() != YAMNET:
        raise ValueError("Unexpected YAMNet weights")
    copyfile(model, out / model.name)
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    net = ort.InferenceSession(str(model), cfg, providers=["CPUExecutionProvider"])
    rows = _records("esc10", cache, esc_fold=None)
    check_split(rows)
    names = sorted({r["category"] for r in rows})
    labels = torch.tensor([names.index(r["category"]) for r in rows])
    folds = torch.tensor([int(r["fold"]) for r in rows])
    features = []
    digest = hashlib.sha256()
    for row in rows:
        ex = _sound(row, dict.fromkeys(names), cache)
        wave = decode(ex.request.blocks)[0]
        digest.update(hashlib.sha256((cache / row["filename"]).read_bytes()).digest())
        frames = net.run(["output_1"], {"waveform": wave})[0]
        features.append(np.concatenate((frames.mean(0), frames.std(0))))
    if digest.hexdigest() != DIGEST:
        raise ValueError("Unexpected ESC-10 data")
    head, t, _, report = fit_folds(torch.from_numpy(np.stack(features)), labels, folds)
    (out / "sound.json").write_text(
        json.dumps(
            dict(
                labels=names,
                temperature=t,
                center=head.center.tolist(),
                scale=head.scale.tolist(),
                weight=head.weight.tolist(),
            ),
            separators=(",", ":"),
        )
    )
    print(json.dumps(report, indent=2))


class Visual(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.vision = model.vision_model
        self.project = model.visual_projection

    def forward(self, x):
        return self.project(self.vision(x).pooler_output)


class Caption(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.text = model.text_model
        self.project = model.text_projection
        self.register_buffer("mask", torch.full((1, 1, 77, 77), -1e6).triu(1))

    def forward(self, x):
        h = self.text.embeddings(input_ids=x)
        h = self.text.encoder(
            inputs_embeds=h, attention_mask=self.mask, is_causal=True
        ).last_hidden_state
        h = self.text.final_layer_norm(h)
        # The end marker has the highest id. Position 0 is the start marker.
        return self.project((h * (x == 49407).unsqueeze(-1)).sum(1))


def visual(source, out):
    model = CLIPModel.from_pretrained(
        source, local_files_only=True, attn_implementation="eager"
    ).eval()
    spec = json.loads((source / "tokenizer.json").read_bytes())["model"]
    spec = {k: spec[k] for k in ("vocab", "merges")}
    spec["scale"] = model.logit_scale.exp().item()
    (out / "bpe.json").write_text(json.dumps(spec, separators=(",", ":")))
    for name, module, x in [
        ("vision", Visual(model), torch.zeros((1, 3, 224, 224))),
        ("caption", Caption(model), torch.tensor([[49406, 320, 2368, 49407] + [0] * 73])),
    ]:
        module.eval()
        path = out / (name + ".onnx")
        torch.onnx.export(
            module,
            (x,),
            str(path),
            opset_version=17,
            dynamo=False,
            input_names=["x"],
            output_names=["embedding"],
        )
        compact(path)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        result = torch.from_numpy(session.run(None, {"x": x.numpy()})[0])
        if nn.functional.cosine_similarity(result, module(x)).item() < 0.999:
            raise ValueError("Export error")
        print(name, path.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path(".cache/bench"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.out.mkdir(parents=True, exist_ok=True)
    visual(args.source / "tinyclip", args.out)
    audio(args.source / "yamnet", args.cache, args.out)
