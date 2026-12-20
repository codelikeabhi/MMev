"""Fit the readout on labeled requests and scale logits on a separate split."""

from collections.abc import Iterable
from pathlib import Path

import torch
from torch.nn import functional as F

from .evaluation import Example, dataset


def _encode(model, source):
    features, questions, labels = [], [], []
    for example in dataset(source) if isinstance(source, Path) else source:
        hidden, _ = model.encode(example.request)
        features.append(hidden)
        for key, question in example.request.questions.items():
            questions.append(question)
            if 1.0 not in example.targets[key]:
                raise ValueError("Fitting requires one target option per question")
            labels.append(example.targets[key].index(1.0))
    if not features:
        raise ValueError("No training or calibration examples")
    return torch.cat(features), questions, torch.tensor(labels)


def fit_temperature(
    logits: torch.Tensor, labels: torch.Tensor, *, beta_bounds=(0.125, 4.0)
) -> float:
    """Minimize held-out NLL by bisection on inverse temperature."""
    if not torch.isfinite(logits.max(dim=-1).values).all():
        raise ValueError("Invalid logits")
    # Masked options have logit -infinity and zero probability.
    finite = logits.masked_fill(torch.isneginf(logits), 0)
    gold = logits.gather(1, labels[:, None]).squeeze(1)
    low, high = beta_bounds
    if not 0 < low <= 1 <= high:
        raise ValueError("Invalid inverse temperature range")
    beta = 1.0
    for _ in range(30):
        expected = (F.softmax(logits * beta, dim=1) * finite).sum(1)
        slope = (expected - gold).mean().item()
        if abs(slope) < 1e-7:
            break
        if slope > 0:
            high = beta
        else:
            low = beta
        beta = (low + high) / 2
    return 1 / beta


def fit(
    model, train: Path | None, calibration: Path | Iterable[Example], output: Path, epochs: int = 5
):
    if train and isinstance(calibration, Path) and train.samefile(calibration):
        raise ValueError("Use a separate calibration split")
    if epochs < 1:
        raise ValueError("Epochs must be positive")
    if output.exists():
        raise ValueError(f"Output already exists: {output}")
    head = model.head
    if (
        getattr(head, "active", None) is not None
        or getattr(head, "exits", None)
        or getattr(head, "probes", None)
    ):
        raise ValueError(
            "This fit command only updates the shared layer. Use the original backbone "
            "or the matching flagship recipe to rebuild a checkpoint with exits or probes."
        )
    trained = 0
    if train:
        features, questions, labels = _encode(model, train)
        trained = len(labels)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0)
        rng = torch.Generator().manual_seed(42)
        for _ in range(epochs):
            for indices in torch.randperm(trained, generator=rng).split(32):
                logits = head(features[indices], [questions[i] for i in indices.tolist()])
                loss = F.cross_entropy(logits, labels[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    with torch.no_grad():
        features, questions, labels = _encode(model, calibration)
        logits = head(features, questions)
        temp = fit_temperature(logits, labels)
        head.temperature.fill_(temp)
        output.parent.mkdir(exist_ok=True, parents=True)
        head.save(output)
    return {
        "train_questions": trained,
        "calibration_questions": len(labels),
        "temperature": temp,
        "calibration_nll_before": F.cross_entropy(logits, labels).item(),
        "calibration_nll_after": F.cross_entropy(logits / temp, labels).item(),
    }
