"""Export the evaluated readouts and a shared set of consecutive BERT blocks for the playground."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto, helper, numpy_helper

from mmev import BertTextEncoder, Specialist


class Stage(torch.nn.Module):
    """One unpadded example per inference. Each stage consumes the previous stage's output."""

    def __init__(self, tower, start, end):
        super().__init__()
        self.embed = tower.embeddings if start == 0 else torch.nn.Identity()
        self.blocks = tower.encoder.layer[start:end]

    def forward(self, x):
        x = self.embed(x)
        for layer in self.blocks:
            x = layer(x)
        return x


def compact(path):
    # Transport only the large constant matrices in float16. Keep arithmetic in float32.
    graph = onnx.load(path)
    casts = []
    for weight in graph.graph.initializer:
        if weight.data_type == TensorProto.FLOAT and len(weight.dims) >= 2:
            name = weight.name
            arr = numpy_helper.to_array(weight).astype(np.float16)
            weight.CopyFrom(numpy_helper.from_array(arr, name + "_fp16"))
            casts.append(helper.make_node("Cast", [weight.name], [name], to=TensorProto.FLOAT))
    for cast in reversed(casts):
        graph.graph.node.insert(0, cast)
    onnx.checker.check_model(graph)
    onnx.save(graph, path)


def readout(model):
    head = model.head
    return dict(
        center=head.center.tolist(),
        scale=head.scale.tolist(),
        weight=head.weight.tolist(),
        temperature=model.temperature,
    )


def export(source, dest, model_path=None):
    torch.set_num_threads(4)
    dest.mkdir(parents=True, exist_ok=True)
    cfg = dict(device="cpu", model_path=model_path)
    encoder = BertTextEncoder(**cfg)
    tasks = {}
    for name in ["ag_news", "trec", "dbpedia_14"]:
        meta = json.loads((source / f"{name}.json").read_text())
        depth = meta["layers"]
        selected = Specialist.load(
            BertTextEncoder(layers=depth, **cfg), source / f"{name}.safetensors"
        )
        full = Specialist.load(encoder, source / f"{name}-full.safetensors")
        if selected.question != full.question:
            raise ValueError("Inconsistent task definitions")
        tasks[name] = dict(
            layers=depth,
            labels=list(selected.question.criteria),
            question=selected.question.instructions,
            selected=readout(selected),
            full=readout(full),
        )
    stages = sorted({m["layers"] for m in tasks.values()} | {encoder.layers})
    vocab = encoder.tokenizer.get_vocab()
    (dest / "model.json").write_text(
        json.dumps(
            dict(stages=stages, tasks=tasks, vocab=sorted(vocab, key=vocab.get)),
            separators=(",", ":"),
        )
    )
    start = 0
    sample = encoder.tokens(["This example is used to trace an unpadded input."]).input_ids
    probes = [
        encoder.tokens([s]).input_ids
        for s in [
            "What city hosted the Olympics?",
            "Canberra",
            "The firm reported a fall in earnings. " * 30,
        ]
    ]
    values = [x.numpy() for x in probes]
    for end in stages:
        path = dest / f"stage-{end}.onnx"
        stage = Stage(encoder.tower, start, end).eval()
        torch.onnx.export(
            stage,
            (sample,),
            str(path),
            opset_version=17,
            dynamo=False,
            input_names=["x"],
            output_names=["features"],
            dynamic_axes={"x": {1: "tokens"}, "features": {1: "tokens"}},
        )
        compact(path)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        values = [session.run(None, {"x": x})[0] for x in values]
        sample = stage(sample)
        for probe, value in zip(probes, values, strict=True):
            ref = encoder.tower(probe, output_hidden_states=True).hidden_states[end].mean(1)
            actual = torch.from_numpy(value).mean(1)
            if torch.nn.functional.cosine_similarity(ref, actual).item() < 0.999:
                raise ValueError("ONNX representation diverged")
        print(end, path.stat().st_size, flush=True)
        start = end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    export(args.source, args.dest, args.model_path)
