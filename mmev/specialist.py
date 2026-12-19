"""Small fixed-task readouts for frozen encoders, trained without gradient updates."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save
from torch.nn import functional as F

from .media import decode
from .model import answer
from .schema import Choice, DecisionRequest, Result
from .training import fit_temperature


@dataclass
class Ridge:
    center: torch.Tensor
    scale: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def fit(cls, features, labels, classes):
        x = features.double()
        if x.ndim != 2 or not x.shape[1] or not x.isfinite().all():
            raise ValueError("Expected a finite feature matrix")
        if labels.shape != (len(x),) or set(labels.tolist()) != set(range(classes)):
            raise ValueError("Need training examples for every class")
        center = x.mean(0)
        scale = x.std(0, unbiased=False).clamp_min(1e-6)
        x = F.normalize((x - center) / scale)
        y = F.one_hot(labels, classes).double()
        # Solve in the smaller space. The dual is cheaper for few examples.
        if len(x) <= x.shape[1]:
            gram = x @ x.T
            gram.diagonal().add_(0.1)
            weight = x.T @ torch.linalg.solve(gram, y)
        else:
            gram = x.T @ x
            gram.diagonal().add_(0.1)
            weight = torch.linalg.solve(gram, x.T @ y)
        return cls(center.float(), scale.float(), weight.float().contiguous())

    def logits(self, x):
        if x.shape[-1] != len(self.center) or not torch.isfinite(x).all():
            raise ValueError("Mismatched or non-finite embedding")
        return F.normalize((x.float() - self.center) / self.scale, dim=-1) @ self.weight


def temperature(logits, labels):
    # Ridge targets are one-hot vectors. Their score range is much narrower
    # than vocabulary logits, so allow a wider range of inverse temperatures.
    return fit_temperature(logits.double(), labels, beta_bounds=(0.1, 100.0))


def _check(request, kind, question):
    if len(request.blocks) != 1 or request.blocks[0].type != kind:
        raise ValueError(f"This specialist requires a single {kind} block")
    if len(request.questions) != 1 or next(iter(request.questions.values())) != question:
        raise ValueError("Use exactly the specialist's trained question and options")


def _feature(encoder, part):
    embedding = torch.as_tensor(encoder(part)).detach().float().cpu()
    if embedding.ndim != 1 or not embedding.numel() or not embedding.isfinite().all():
        raise ValueError("Encoder must return a finite vector")
    return embedding


class Specialist:
    """An encoder supplies kind, signature and a callable taking one decoded part."""

    def __init__(self, encoder, question: Choice, head: Ridge, scale: float):
        if encoder.kind not in ("text", "image", "audio") or not encoder.signature:
            raise ValueError("Expected a single-part encoder with a stable signature")
        if not isinstance(question, Choice):
            raise ValueError("This specialist requires a choice question")
        width = head.center.numel()
        if (
            not width
            or head.center.shape != (width,)
            or head.scale.shape != (width,)
            or head.weight.shape != (width, len(question.criteria))
            or not (head.scale > 0).all()
            or any(
                t.dtype != torch.float32 or not torch.isfinite(t).all() for t in vars(head).values()
            )
            or not 0.01 <= scale <= 10
        ):
            raise ValueError("Invalid specialist weights or temperature")
        self.encoder = encoder
        self.question = question
        self.head = head
        self.temperature = scale
        self.model_id = f"mmev-{encoder.kind}-specialist"
        self.backend = "ridge"
        self.revision = encoder.signature
        self.device = getattr(encoder, "device", None)

    @classmethod
    def fit(cls, encoder, train, calibration, *, augment=None):
        """Use distinct training and calibration examples for a fixed choice schema."""
        question = None
        seen = set()
        data = []
        for examples, transform in ((train, augment), (calibration, None)):
            vectors, labels = [], []
            for ex in examples:
                if question is None:
                    question = next(iter(ex.request.questions.values()))
                    if not isinstance(question, Choice):
                        raise ValueError("Training needs a choice question")
                _check(ex.request, encoder.kind, question)
                target = next(iter(ex.targets.values()))
                if 1.0 not in target:
                    raise ValueError("Expected one true label")
                part = decode(ex.request.blocks)[0]
                for sample in [part, transform(part)] if transform is not None else [part]:
                    vector = _feature(encoder, sample)
                    if vectors and vector.shape != vectors[0].shape:
                        raise ValueError("Inconsistent feature dimensions")
                    vectors.append(vector)
                    labels.append(target.index(1.0))
            if not vectors:
                raise ValueError("Need both training and calibration examples")
            hashes = {hashlib.sha256(v.numpy().tobytes()).digest() for v in vectors}
            if seen & hashes:
                raise ValueError("Training and calibration embeddings overlap")
            seen = hashes
            data.append((torch.stack(vectors), torch.tensor(labels)))
        (x, y), (valid, target) = data
        head = Ridge.fit(x, y, len(question.criteria))
        return cls(encoder, question, head, temperature(head.logits(valid), target))

    def _metadata(self):
        metadata = {
            "format": "mmev-ridge-v1",
            "kind": self.encoder.kind,
            "encoder": self.revision,
            "question": self.question.model_dump_json(),
            "temperature": str(self.temperature),
        }
        # Keep existing three-layer artifacts byte-compatible.
        depth = getattr(self.encoder, "layers", None)
        if self.encoder.kind == "audio" and type(depth) is int and depth != 3:
            metadata["audio_layers"] = str(depth)
        groups = getattr(self.encoder, "perch_groups", None)
        if groups is not None:
            metadata["perch_groups"] = groups
        return metadata

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(save(vars(self.head), metadata=self._metadata()))

    @classmethod
    def load(cls, encoder, path):
        try:
            with safe_open(str(path), framework="pt") as f:
                meta = f.metadata() or {}
                if (
                    meta.get("format") != "mmev-ridge-v1"
                    or meta.get("kind") != encoder.kind
                    or meta.get("encoder") != encoder.signature
                    or set(f.keys()) != {"center", "scale", "weight"}
                ):
                    raise ValueError("Specialist and encoder do not match")
                head = Ridge(f.get_tensor("center"), f.get_tensor("scale"), f.get_tensor("weight"))
                return cls(
                    encoder,
                    Choice.model_validate_json(meta["question"]),
                    head,
                    float(meta["temperature"]),
                )
        except (SafetensorError, KeyError) as exc:
            raise ValueError("Malformed specialist artifact") from exc

    def info(self):
        digest = hashlib.sha256(str(self._metadata()).encode())
        for v in vars(self.head).values():
            digest.update(v.contiguous().numpy())
        return {
            "id": self.model_id,
            "backend": self.backend,
            "revision": self.revision,
            "modalities": [self.encoder.kind],
            "packed": False,
            "device": str(self.device) if self.device else None,
            "temperature": self.temperature,
            "head_sha256": digest.hexdigest(),
            **(
                {"audio_layers": self.encoder.layers}
                if self.encoder.kind == "audio"
                and type(getattr(self.encoder, "layers", None)) is int
                else {}
            ),
        }

    @torch.inference_mode()
    def predict(self, request: DecisionRequest):
        if request.model not in ("mmev", self.model_id):
            raise ValueError("Requested model is not loaded")
        _check(request, self.encoder.kind, self.question)
        logits = self.head.logits(_feature(self.encoder, decode(request.blocks)[0]))
        probs = (logits.double() / self.temperature).softmax(0)
        if not probs.isfinite().all():
            raise ValueError("Invalid specialist probabilities")
        name = next(iter(request.questions))
        return Result(
            model=self.model_id, answers={name: answer(self.question, probs.tolist())}, usage=None
        )

    def classify(self, block):
        return self.predict(DecisionRequest(input=block, questions={"class": self.question}))
