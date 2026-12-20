"""Add a fitted correction to packed logits from the same forward pass."""

import hashlib

import torch
from torch import nn


def fingerprint(kind, question):
    # A change to the order, descriptions or instructions can reverse the task.
    payload = kind + "\n" + question.model_dump_json()
    return hashlib.sha256(payload.encode()).digest()


def pool(tokens):
    """Gemma has already removed padding from the vision tower's output."""
    if tokens.ndim != 2 or not len(tokens):
        raise ValueError("Expected nonempty visual tokens")
    x = tokens.float().cpu()
    return torch.cat((x.mean(0), x.std(0, unbiased=False)))


class VisionProbe(nn.Module):
    """One ridge classifier tied to a set of complete, ordered question schemas."""

    def __init__(
        self, schemas, center, scale, weight, strength, temperature, *, question_only=None
    ):
        super().__init__()
        if (
            schemas.dtype != torch.uint8
            or schemas.ndim != 2
            or schemas.shape[1] != 32
            or not 1 <= len(schemas) <= 4096
            or center.ndim != 1
            or not center.numel()
            or scale.shape != center.shape
            or (scale <= 0).any()
            or weight.ndim != 2
            or weight.shape[0] != center.numel()
            or not 2 <= weight.shape[1] <= 26
            or strength.shape
            or not 0 < strength <= 100
            or temperature.shape
            or not 0.01 <= temperature <= 10
            or any(
                t.dtype != torch.float32 or not t.isfinite().all()
                for t in (center, scale, weight, strength, temperature)
            )
        ):
            raise ValueError("Invalid vision probe")
        if question_only is not None and (
            question_only.dtype != torch.bool or question_only.shape or not question_only.item()
        ):
            raise ValueError("Invalid question feature flag")
        self.register_buffer("question_only", question_only)
        self.keys = frozenset(bytes(row) for row in schemas.tolist())
        if len(self.keys) != len(schemas):
            raise ValueError("Duplicate visual schema")
        self.register_buffer("schemas", schemas)
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.register_buffer("weight", weight)
        self.register_buffer("strength", strength)
        self.register_buffer("temperature", temperature)

    def forward(self, visual, question, logits):
        from .specialist import Ridge

        if self.weight.shape[1] != logits.numel():
            raise ValueError("Wrong number of visual options")
        if self.question_only is not None:
            x = question
        else:
            x = visual if len(self.center) == len(visual) else torch.cat((visual, question))
        update = Ridge(self.center, self.scale, self.weight).logits(x)
        return ((logits + self.strength * update) / self.temperature).softmax(-1)


def read_probes(tensors):
    ids = {k.split(".")[1] for k in tensors if k.startswith("probes.")}
    if len(ids) > 64 or ids != {str(i) for i in range(len(ids))}:
        raise ValueError("Invalid vision probe indices")
    probes = nn.ModuleList()
    seen = set()
    for i in range(len(ids)):
        prefix = f"probes.{i}."
        keys = ("schemas", "center", "scale", "weight", "strength", "temperature")
        probe = VisionProbe(
            *(tensors[prefix + k] for k in keys),
            question_only=tensors.get(prefix + "question_only"),
        )
        if seen.intersection(probe.keys):
            raise ValueError("Overlapping vision probes")
        seen.update(probe.keys)
        probes.append(probe)
    return probes


def match_probes(request, probes):
    if (
        not probes
        or len(request.blocks) != 1
        or request.blocks[0].type not in ("image", "document")
    ):
        return {}
    matches = {}
    for name, question in request.questions.items():
        key = fingerprint(request.blocks[0].type, question)
        for probe in probes:
            if key in probe.keys:
                matches[name] = probe
                break
    return matches
