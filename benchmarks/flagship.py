"""Cache frozen packed features, train the shared readout and evaluate a locked checkpoint."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from mmev.support import Support

# The frozen projection alone is insufficient to identify preprocessing and chat formatting.
PROCESSOR = {
    "config.json": "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330",
    "chat_template.jinja": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "tokenizer.json": "ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
}


def hash_value(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def encode(model, items, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    i = 0
    for i, item in enumerate(items, 1):
        req = item.example.request
        request_hash = hash_value(req.model_dump(mode="json"))
        blocks = [hash_value(b.model_dump(mode="json")) for b in req.blocks]
        data = dict(
            split=item.split,
            source=item.source,
            group=item.group,
            request=request_hash,
            inputs=blocks,
            types=[b.type for b in req.blocks],
            questions={k: q.model_dump(mode="json") for k, q in req.questions.items()},
            targets=item.example.targets,
        )
        path = folder / f"{i:05}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as cached:
                if json.loads(str(cached["record"])) != data:
                    raise ValueError(f"Cache does not match {path}")
        else:
            vectors, _ = model.encode(req)
            with path.with_suffix(".tmp").open("wb") as f:
                np.savez(f, features=vectors.numpy(), record=json.dumps(data))
            path.with_suffix(".tmp").replace(path)
        if i % 25 == 0:
            print(folder.name, i, item.source, round(time.monotonic() - start, 1), flush=True)
    if not i or len(list(folder.glob("*.npz"))) != i:
        raise ValueError(f"Unexpected cache size for {folder.name}")
    print("Complete", folder.name, i, round(time.monotonic() - start, 1), flush=True)


class Panel:
    """One row per decision. The backbone sees neither labels nor provenance."""

    def __init__(self, samples):
        self.source = []
        self.group = []
        self.groups = []
        modalities = []
        schemas = []
        codes = []
        values = []
        widths = []
        indices = []
        gold = []
        self.requests = len(samples)
        self.counts = {}
        for r, features in samples:
            for x, (name, question) in zip(features, r["questions"].items(), strict=True):
                y = r["targets"][name]
                if sum(y) != 1 or 1.0 not in y:
                    raise ValueError("Expected a hard label")
                self.source.append(r["source"])
                self.group.append(r["group"])
                self.groups.append((r["source"], name))
                modalities.append(Support.modality(r["types"]))
                schemas.append(
                    Support.schema(modalities[-1], question["type"], question.get("criteria"))
                )
                codes.append(Support.code(question["type"], len(y)))
                values.append(x)
                widths.append(len(y))
                indices.append(0 if question["type"] == "noul" else 2)
                gold.append(y.index(1.0))
                for kind in set(r["types"]):
                    self.counts[kind] = self.counts.get(kind, 0) + 1
        self.x = torch.from_numpy(np.stack(values))
        self.y = torch.tensor(gold)
        self.codes = torch.tensor(codes)
        self.modalities = torch.tensor(modalities)
        self.schemas = torch.tensor(schemas)
        position = torch.arange(max(widths))
        self.ids = position[None] + torch.tensor(indices)[:, None]
        self.mask = position[None] >= torch.tensor(widths)[:, None]
        if not self.x.isfinite().all():
            raise ValueError("Non-finite encoder output")

    def logits(self, weight, original=None, support=None, active=None):
        z = self.x @ weight.T
        if support is not None:
            factor = support(self.x, self.codes if active is None else self.schemas)
            if active is not None:
                factor = factor * active[self.modalities, None]
            z = torch.lerp(self.x @ original.T, z, factor)
        return (30 * (z / 30).tanh()).gather(1, self.ids).masked_fill(self.mask, -torch.inf)


def load_panels(cache, folders):
    buckets = {}
    seen = {}
    ledger = []
    for name in folders:
        for path in sorted((cache / name).glob("*.npz")):
            with np.load(path, allow_pickle=False) as saved:
                record = json.loads(str(saved["record"]))
                vectors = saved["features"]
            split = record["split"]
            family = record["source"].removeprefix("pdf-").removesuffix("-ticket")
            keys = [(family, record["group"]), ("request", record["request"])]
            keys.extend(("block", k) for k in record["inputs"])
            for key in keys:
                if seen.setdefault(key, split) != split:
                    raise ValueError(f"Evidence or group crosses splits at {name}/{path.name}")
            ledger.append(hash_value(record))
            buckets.setdefault(split, []).append((record, vectors))
    return {k: Panel(v) for k, v in buckets.items()}, hash_value(ledger)


def fit_weight(train, original, strength):
    """Standardize feature scales, learn a regularized update, then fold it into the readout."""
    from torch.nn import functional as F

    if not strength > 0:
        raise ValueError("Strength must be positive")
    divisor = train.x.square().mean(0).sqrt().clamp(min=0.25) * train.x.shape[1] ** 0.5
    delta = torch.zeros_like(original, requires_grad=True)
    optim = torch.optim.LBFGS([delta], max_iter=90, history_size=12, line_search_fn="strong_wolfe")

    def step():
        optim.zero_grad()
        logits = train.logits(original + delta / divisor)
        loss = (
            F.cross_entropy(logits, train.y, reduction="sum")
            + strength * 0.5 * delta.square().sum()
        )
        loss.backward()
        return loss

    optim.step(step)
    return original + delta.detach() / divisor


def numbers(panel, weight, temperature=1.0, original=None, support=None):
    logits = panel.logits(weight, original, support) / temperature
    y = panel.y
    probs = logits.softmax(-1)
    hits = logits.argmax(1) == y
    nll = -logits.log_softmax(-1).gather(1, y[:, None]).flatten()
    brier = (probs - torch.nn.functional.one_hot(y, probs.shape[1])).square().sum(-1)

    def scores(idx):
        return dict(
            questions=len(idx),
            correct=int(hits[idx].sum()),
            accuracy=hits[idx].double().mean().item(),
            nll=nll[idx].mean().item(),
            brier=brier[idx].mean().item(),
        )

    by_source = {}
    for i, source in enumerate(panel.source):
        by_source.setdefault(source, []).append(i)
    results = {k: scores(v) for k, v in by_source.items()}
    macro = {
        k: float(np.mean([r[k] for r in results.values()])) for k in ("accuracy", "brier", "nll")
    }
    return dict(micro=scores(list(range(len(y)))), macro=macro, sources=results)


DEVELOPMENT = (
    "text_cases",
    "digits",
    "environment",
    "images",
    "actions",
    "paper_cases",
    "payments",
    "sensors",
    "paired_audio",
)


def select(panels, original):
    from mmev.training import fit_temperature

    train = panels["train"]
    dev = panels["dev"]
    calibration = panels["calibration"]
    results = {}
    best = None
    for strength in (10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01):
        weight = fit_weight(train, original, strength)
        stats = numbers(dev, weight)
        results[str(strength)] = stats
        print("dev", strength, stats["macro"], flush=True)
        key = (-stats["macro"]["accuracy"], stats["macro"]["brier"])
        if best is None or key < best[0]:
            best = (key, strength, weight)
    _, strength, weight = best
    temp = fit_temperature(calibration.logits(weight), calibration.y)
    return (
        weight,
        temp,
        dict(
            strength=strength,
            dev=results,
            baseline=numbers(dev, original),
            calibration=numbers(calibration, weight, temp),
        ),
    )


TEST = ("holdout", "transfer_test")


def paired(panel, original, trained, temperature, support=None):
    """Stratify resampling by source and resample complete groups within each source."""
    a = panel.logits(original).softmax(1).numpy()
    b = (panel.logits(trained, original, support) / temperature).softmax(1).numpy()
    return compare_predictions(panel, a, b)


def compare_predictions(panel, a, b, *, subsets=None):
    """Use the same grouped comparison for cached projections and live predictions."""
    from collections import defaultdict

    from mmev.evaluation import metrics

    for p in (a, b):
        if (
            p.shape != tuple(panel.mask.shape)
            or not np.isfinite(p).all()
            or (p < 0).any()
            or (p[panel.mask.numpy()] != 0).any()
            or not np.allclose(p.sum(1), 1)
        ):
            raise ValueError("Invalid probabilities for this panel")
    y = panel.y.numpy()
    target = np.eye(a.shape[1])[y]
    delta = (b.argmax(1) == y).astype(int) - (a.argmax(1) == y).astype(int)
    groups = defaultdict(list)
    for i, source in enumerate(panel.source):
        groups[source].append(i)

    def compare(rows):
        rng = np.random.default_rng(42)
        diff = np.zeros(10000)
        sizes = np.zeros(10000)
        units = 0
        for indices in rows.values():
            clusters = defaultdict(list)
            for index in indices:
                clusters[panel.group[index]].append(index)
            units += len(clusters)
            values = np.array([(delta[v].sum(), len(v)) for v in clusters.values()])
            for offset in range(0, 10000, 500):
                draws = rng.integers(0, len(values), (500, len(values)))
                totals = values[draws].sum(1)
                diff[offset : offset + 500] += totals[:, 0]
                sizes[offset : offset + 500] += totals[:, 1]
        indices = [i for group in rows.values() for i in group]

        def score(p):
            return metrics(list(zip(p[indices], target[indices], strict=True)))

        return dict(
            baseline=score(a),
            fitted=score(b),
            groups=units,
            fixed=int((delta[indices] > 0).sum()),
            regressed=int((delta[indices] < 0).sum()),
            accuracy_change_95=np.quantile(diff / sizes, [0.025, 0.975]).tolist(),
        )

    outputs = {name: compare({name: idx}) for name, idx in groups.items()}
    if subsets is not None:
        return dict(
            sources=outputs,
            **{name: compare({k: groups[k] for k in names}) for name, names in subsets.items()},
        )
    transfer = {k: v for k, v in groups.items() if k.startswith("transfer-")}
    if not transfer:
        # Rendered document and ticket tests reuse items from the text and audio tests.
        primary = {
            k: v
            for k, v in groups.items()
            if not k.startswith("pdf-") and not k.endswith("-ticket")
        }
        return dict(
            sources=outputs,
            primary=compare(primary),
            documents=compare({k: v for k, v in groups.items() if k.startswith("pdf-")}),
            text=compare({k: v for k, v in groups.items() if k.startswith("kev-")}),
        )
    clean = {k: [i for i in v if panel.variant[i] == "clean"] for k, v in transfer.items()}
    # Keep constructed tests and overlapping AudioMNIST recordings out of the external aggregate.
    external = {
        k: v
        for k, v in groups.items()
        if k not in transfer and k not in {"statements", "AudioMNIST-ticket"}
    }
    return dict(
        sources=outputs,
        transfer_all=compare(transfer),
        transfer_clean=compare(clean),
        external=compare(external),
    )


def test_report(cache, original, trained, temp, support=None):
    from mmev.benchmarks import _records

    panels, ledger = load_panels(cache, DEVELOPMENT + TEST)
    panel = panels["test"]
    rows = _records("kev-transfer-test", cache.parents[1] / "bench")
    if panel.requests != 1670 or len(panel.y) != 1958 or len(rows) != 764:
        raise ValueError("Incomplete evaluation set")
    panel.variant = [""] * (len(panel.y) - len(rows)) + [r["_meta"]["variant"] for r in rows]
    return dict(
        ledger=ledger,
        requests=panel.requests,
        questions=len(panel.y),
        **paired(panel, original, trained, temp, support),
    )


def gated_fit(panels, original):
    from mmev.training import fit_temperature

    weight, _, report = select(panels, original)
    train, dev, calibration = (panels[k] for k in ("train", "dev", "calibration"))
    support = Support.fit(train.x, train.groups, train.codes)
    temperature = fit_temperature(calibration.logits(weight, original, support), calibration.y)
    report["gated_dev"] = numbers(dev, weight, temperature, original, support)
    report["gated_calibration"] = numbers(calibration, weight, temperature, original, support)
    report["temperature"] = temperature
    report["splits"] = {
        k: dict(requests=v.requests, decisions=len(v.y), modalities=v.counts)
        for k, v in panels.items()
    }
    return weight, temperature, support, report


def train(model, args, cache):
    from mmev.checkpoint import export_checkpoint
    from mmev.model import CHECKPOINT, REVISION

    panels, ledger = load_panels(cache, DEVELOPMENT)
    if {k: len(p.y) for k, p in panels.items()} != {"train": 2916, "dev": 724, "calibration": 704}:
        raise ValueError("Incomplete training, development or calibration data")
    weight, temp, support, report = gated_fit(panels, model.head.original)
    report["ledger"] = ledger
    with torch.no_grad():
        model.head.weight.copy_(weight)
        model.head.temperature.fill_(temp)
        model.head.support = support
    export_checkpoint(
        args.model_path,
        args.output,
        model.head,
        name=args.output.name,
        backbone=CHECKPOINT,
        revision=REVISION,
    )
    return report


def main():
    import argparse

    import flagship_data as data
    from zero_shot import check_weights

    from mmev import MMev

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument(
        "--model-path",
        required=True,
        type=Path,
        help="Unmodified Gemma folder for training or a complete MMev folder for evaluation",
    )
    parser.add_argument("--data", default=Path(".cache/flagship-data"), type=Path)
    parser.add_argument(
        "--prepare",
        action="store_true",
        help="Download pinned public inputs into the private dataset cache",
    )
    parser.add_argument("--output", type=Path, help="New checkpoint folder for training")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    training = args.action == "train"
    if training and (not args.output or args.output.exists()):
        parser.error("Training requires a new --output directory")
    if args.report.exists():
        parser.error("Choose a new report path")
    check_weights(args.model_path)
    for filename, digest in PROCESSOR.items():
        data.checked(args.model_path / filename, digest)
    if args.prepare:
        data.prepare(args.data, include_test=not training)
    cache = args.data / "flagship/cache"
    if training:
        if (args.model_path / "mmev.json").exists():
            parser.error("Use the original untrained backbone for training")
        model = MMev(model_path=args.model_path, backend="gemma", offline=True)
    else:
        model = MMev.from_pretrained(args.model_path)
        if model.head.active is not None or model.head.exits:
            parser.error("Use benchmarks/release_audit.py for v2 checkpoints")
    if model.head.softcap != 30 or model.head.bias is not None:
        raise ValueError("Unexpected Gemma readout")
    for name in DEVELOPMENT if training else DEVELOPMENT + TEST + ("confirmation",):
        encode(model, getattr(data, name)(args.data), cache / name)
    if training:
        results = train(model, args, cache)
    else:
        h = model.head
        settings = (h.original, h.weight.detach(), h.temperature, h.support)
        panels, ledger = load_panels(cache, DEVELOPMENT + TEST + ("confirmation",))
        confirm = panels["confirm"]
        if confirm.requests != 1114 or len(confirm.y) != 1234:
            raise ValueError("Incomplete confirmation data")
        results = dict(
            diagnostic=test_report(cache, *settings),
            confirmation=dict(
                ledger=ledger,
                requests=confirm.requests,
                questions=len(confirm.y),
                **paired(confirm, *settings),
            ),
        )
    results["model"] = model.info()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
