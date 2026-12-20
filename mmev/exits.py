"""Typed early exits using the audio layers already present in a packed Gemma checkpoint."""

from copy import copy
from dataclasses import dataclass

import torch
from torch import nn

from .audio_intent import output_indices
from .schema import Choice, Noul


class AudioExit(nn.Module):
    """A calibrated linear classifier fitted to one complete choice schema."""

    def __init__(self, question, depth, center, scale, weight, temperature):
        super().__init__()
        if (
            not isinstance(question, Choice)
            or type(depth) is not int
            or not 1 <= depth <= 1024
            or center.ndim != 1
            or not center.numel()
            or scale.shape != center.shape
            or weight.shape != (center.numel(), len(question.criteria))
            or not 0.01 <= temperature <= 10
            or (scale <= 0).any()
            or any(
                t.dtype != torch.float32 or not t.isfinite().all() for t in (center, scale, weight)
            )
        ):
            raise ValueError("Invalid audio exit")
        self.question = question
        self.depth = depth
        self.register_buffer(
            "schema_bytes",
            torch.tensor(list(question.model_dump_json().encode()), dtype=torch.uint8),
        )
        self.register_buffer("layer", torch.tensor(depth))
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)
        self.register_buffer("weight", weight)
        self.register_buffer("temperature", torch.tensor(temperature, dtype=torch.float64))

    @classmethod
    def restore(cls, state):
        raw = state["schema_bytes"]
        if (
            raw.dtype != torch.uint8
            or raw.ndim != 1
            or raw.numel() > 1_000_000
            or state["layer"].shape
            or state["temperature"].shape
        ):
            raise ValueError("Invalid audio exit schema")
        question = Choice.model_validate_json(raw.numpy().tobytes())
        route = cls(
            question,
            state["layer"].item(),
            state["center"],
            state["scale"],
            state["weight"],
            state["temperature"].item(),
        )
        if not torch.equal(route.schema_bytes, raw):
            raise ValueError("Expected canonical audio exit schema")
        return route

    def forward(self, frames, mask):
        from .audio import statistics
        from .specialist import Ridge

        vector = statistics(frames.cpu(), mask.cpu())
        logits = Ridge(self.center, self.scale, self.weight).logits(vector)
        return (logits.double() / self.temperature).softmax(-1)


def read_exits(tensors):
    prefixes = {k.split(".")[1] for k in tensors if k.startswith("exits.")}
    if len(prefixes) > 64 or prefixes != {str(i) for i in range(len(prefixes))}:
        raise ValueError("Invalid audio exit indices")
    routes = nn.ModuleList()
    for i in range(len(prefixes)):
        prefix = f"exits.{i}."
        route = AudioExit.restore(
            {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)}
        )
        if any(old.question == route.question for old in routes):
            raise ValueError("Duplicate audio exit schema")
        routes.append(route)
    return routes


@dataclass(frozen=True)
class _MappedExit:
    """Per-request view of an exit. Never change the checkpoint or its label order."""

    route: AudioExit
    question: Choice | Noul
    indices: tuple[int, ...]

    @property
    def depth(self):
        return self.route.depth

    def __call__(self, frames, mask):
        probabilities = self.route(frames, mask)
        if isinstance(self.question, Noul):
            yes = probabilities[self.indices[0]]
            return torch.stack((1 - yes, yes))
        return probabilities[list(self.indices)]


def match_exits(request, exits):
    if not exits or len(request.blocks) != 1 or request.blocks[0].type != "audio":
        return {}
    matches = {}
    for name, q in request.questions.items():
        if not isinstance(q, (Choice, Noul)):
            continue
        # A checkpoint's own exact schema always takes precedence over aliases.
        exact = next((route for route in exits if route.question == q), None)
        if exact is not None:
            matches[name] = exact
            continue
        candidates = [
            _MappedExit(route, q, order)
            for route in exits
            if (order := output_indices(route.question, q)) is not None
        ]
        if len(candidates) == 1:
            matches[name] = candidates[0]
    return matches


def audio_prefix(tower, inputs, depths):
    # A private view shares all parameters, without changing the live tower's
    # configuration, layer list or output projection during concurrent calls.
    frames = inputs["input_features"]
    mask = inputs["input_features_mask"]
    if len(depths) > 1:
        # A single tower pass serves questions trained at different depths.
        return tower(frames, attention_mask=mask, output_hidden_states=True, return_dict=True)
    prefix = copy(tower)
    prefix.config = copy(tower.config)
    prefix.config.num_hidden_layers = next(iter(depths))
    prefix._modules = tower._modules.copy()
    prefix.output_proj = nn.Identity()
    return prefix(frames, attention_mask=mask, output_hidden_states=False, return_dict=True)
