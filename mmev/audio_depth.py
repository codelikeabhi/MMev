"""Choose the shallowest best Gemma audio prefix by group-held-out accuracy."""

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open

from .audio import GemmaAudioEncoder
from .evaluation import labeled
from .media import decode
from .schema import Choice
from .sound_models import MODELS, SoundEncoder, signature
from .specialist import Ridge, Specialist, _feature, temperature


def load_audio(path, **settings):
    """Load the selected prefix. Heads saved before depth selection used three layers."""
    try:
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
        if meta.get("format") != "mmev-ridge-v1" or meta.get("kind") != "audio":
            raise ValueError("Expected an audio specialist")
        depth = int(meta.get("audio_layers", "3"))
    except (ValueError, SafetensorError) as exc:
        raise ValueError("Invalid audio specialist metadata") from exc
    groups = meta.get("perch_groups")
    if groups is not None and meta.get("encoder") != signature("perch", groups):
        raise ValueError("Perch label groups and encoder signature do not match")
    for name in MODELS:
        if meta.get("encoder") == signature(name, groups):
            if (
                settings.get("model")
                or settings.get("revision")
                or settings.get("device", "auto") not in ("cpu", "auto")
            ):
                raise ValueError(
                    "This head uses a pinned CPU model. Use --model-path for a local copy."
                )
            return Specialist.load(
                SoundEncoder(
                    name,
                    model_path=settings.get("model_path"),
                    offline=settings.get("offline", False),
                    groups=json.loads(groups) if groups is not None else None,
                ),
                path,
            )
    return Specialist.load(GemmaAudioEncoder(layers=depth, **settings), path)


def folded_audio(path: Path):
    """Read a fold assignment alongside each labeled request. Never tokenize this field."""
    groups = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                fold = data["fold"]
                for field in ("group_id", "pair_id"):
                    if field in data:
                        key = (field, data[field])
                        if groups.setdefault(key, fold) != fold:
                            raise ValueError("A group crosses folds")
                yield fold, labeled(data)
            except (KeyError, ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"Invalid folded example at {path}:{line_number}. {exc}") from exc


@dataclass
class AudioPlan:
    selected: Specialist
    correct_by_layer: list[int]
    examples: int
    folds: int
    controls: dict[int, Specialist]

    def report(self):
        return dict(
            examples=self.examples,
            folds=self.folds,
            correct_by_layer=self.correct_by_layer,
            selected=self.selected.info(),
        )


def _train_depths(x, y, folds, classes):
    """Compute out-of-fold logits before refitting each readout on all examples."""
    if len(folds) < 2:
        raise ValueError("Depth selection needs at least two folds")
    if any(set(y[~mask].tolist()) != set(range(classes)) for mask in folds):
        raise ValueError("Every training split must include every class")
    scores, heads = [], []
    for features in x.unbind(1):
        held_out = torch.empty((len(y), classes))
        for mask in folds:
            head = Ridge.fit(features[~mask], y[~mask], classes)
            held_out[mask] = head.logits(features[mask])
        scores.append(int((held_out.argmax(1) == y).sum()))
        heads.append((Ridge.fit(features, y, classes), temperature(held_out, y)))
    return scores, heads


def _fit_folds(folded_examples, probe):
    seen = set()
    pairs = {}
    groups = defaultdict(list)
    vectors, labels = [], []
    question = None
    for fold, example in folded_examples:
        if type(fold) not in (str, int) or not str(fold).strip():
            raise ValueError("Each example needs a fold name or number")
        if example.pair_id is not None and pairs.setdefault(example.pair_id, fold) != fold:
            raise ValueError("A pair crosses folds")
        req = example.request
        if len(req.blocks) != 1 or req.blocks[0].type != "audio" or len(req.questions) != 1:
            raise ValueError("Expected one audio clip and one choice question")
        key, q = next(iter(req.questions.items()))
        if not isinstance(q, Choice) or (question is not None and question != q):
            raise ValueError("Use the same choice question across folds")
        question = q
        target = example.targets[key]
        if 1.0 not in target:
            raise ValueError("Expected one correct choice")
        waveform = decode(req.blocks)[0]
        digest = hashlib.sha256(waveform.tobytes()).digest()
        if digest in seen:
            raise ValueError("Duplicate decoded audio in development data")
        seen.add(digest)
        if not vectors:
            reference = waveform
        groups[fold].append(len(vectors))
        vectors.append(probe(waveform))
        labels.append(target.index(1.0))
    if not vectors:
        raise ValueError("Expected labeled audio examples")
    masks = []
    for indices in groups.values():
        mask = torch.zeros(len(vectors), dtype=torch.bool)
        mask[indices] = True
        masks.append(mask)
    scores, heads = _train_depths(
        torch.stack(vectors), torch.tensor(labels), masks, len(question.criteria)
    )
    return question, scores, heads, len(labels), len(groups), reference, vectors[0]


def fit_sound(encoder, folded_examples):
    """Fit a single frozen sound encoder with out-of-fold temperature scaling."""
    if encoder.kind != "audio":
        raise ValueError("Expected an audio encoder")
    question, scores, heads, n, folds, _, _ = _fit_folds(
        folded_examples, lambda x: _feature(encoder, x)[None, :]
    )
    return AudioPlan(Specialist(encoder, question, *heads[0]), scores, n, folds, {})


def fit_audio(folded_examples, *, controls=(), **settings):
    """Fit a choice specialist on (fold, Example) pairs. Keep the test data separate.

    Place related clips in the same fold. Every clip is scored by a model that
    did not fit its fold. The best accuracy wins, with ties going to fewer blocks.
    """
    tower = GemmaAudioEncoder(layers=None, **settings)
    if any(type(k) is not int or not 1 <= k <= tower.layers for k in controls):
        raise ValueError("Invalid control depth")
    question, scores, heads, n, folds, reference, first = _fit_folds(
        folded_examples, lambda x: tower.encode(x, probe=True)
    )
    depth = scores.index(max(scores)) + 1
    specialists = {}
    for k in sorted({depth, *controls}):
        encoder = tower if k == tower.layers else GemmaAudioEncoder(layers=k, **settings)
        # A standalone prefix must reproduce the vector used during selection.
        if not torch.equal(encoder(reference), first[k - 1]):
            raise ValueError("Loaded audio prefix differs from the probed layer")
        specialists[k] = Specialist(encoder, question, *heads[k - 1])
    return AudioPlan(specialists[depth], scores, n, folds, {k: specialists[k] for k in controls})
