"""Check a frozen candidate on new groups and replay the earlier comparisons."""

import argparse
import json
from copy import deepcopy
from itertools import product
from pathlib import Path
from random import Random

import flagship_data as data
import numpy as np
import release_audio
import release_documents
from flagship import TEST, compare_predictions, encode, load_panels
from flagship_replay import replay, save_reference
from flagship_v2 import FOLDERS

from mmev import MMev
from mmev.audit import LocalServer
from mmev.checkpoint import BACKBONE_FILES, HEAD, PackedCheckpoint
from mmev.evaluation import distributions, labeled
from mmev.exits import match_exits


def receipts():
    """Both partners are reused with opposite match labels within each group."""
    rng = Random(732)
    levels = ["Underpaid", "Paid in full", "Overpaid"]
    for i in range(32):
        key = f"Booking {9000 + i}"
        for due, paid in product(rng.sample(range(100, 975), 2), repeat=2):
            document = data.card("Reservation", f"Price: USD {due}", key, pdf=True)
            deposit = dict(type="text", text=f"Transfer for {key}: USD {paid}.00 received.")
            questions = dict(
                match=data.binary(
                    "Does the bank transfer exactly match the price on the reservation?",
                    due == paid,
                ),
                status=data.choice(
                    "Compare the transfer with the booked price.",
                    levels,
                    levels[1 + (paid > due) - (paid < due)],
                ),
            )
            yield data.Item(
                "audit",
                "mixed-receipts",
                key,
                labeled(dict(input=[document, deposit], questions=questions)),
            )


def audit(root):
    yield from release_audio.build(root)
    yield from release_documents.build(root)
    yield from data.text_cases(root, confirm=True, extra=True)
    yield from data.paper_cases(root, confirm=True, extra=True)
    yield from data.test_images(root, audit=True)
    yield from data.actions(root, audit=True)
    yield from receipts()


def cohorts(panel):
    names = sorted(set(panel.source))
    subsets = {}
    for key, prefix in (("text", "kev-"), ("documents", "pdf-kev-"), ("transfer", "transfer-")):
        if group := [s for s in names if s.startswith(prefix)]:
            subsets[key] = group
    if "AudioMNIST-ticket" in names and "pdf-kev-agnews" in names:
        primary = [s for s in names if s != "AudioMNIST-ticket" and not s.startswith("pdf-")]
        subsets["primary"] = primary
        subsets["excluding_digits"] = [s for s in primary if s != "AudioMNIST"]
    if "real-pdf" in names:
        # Present generated mixed evidence and secondary renderings separately.
        subsets["primary"] = [
            s for s in names if not s.startswith("pdf-") and s != "mixed-receipts"
        ]
    return subsets


def reference(model, panel, items):
    """Score the shared projection in one batch and recompute any early exits from the clips."""
    h = model.head
    probs = (
        (panel.logits(h.weight.detach(), h.original, h.support, h.active) / h.temperature)
        .softmax(1)
        .numpy()
    )
    if h.exits:
        i = 0
        for item in items:
            ex = item.example
            req = ex.request
            if routes := match_exits(req, h.exits):
                result = model.predict(req)
                for j, (_, p, _) in enumerate(distributions(ex, result)):
                    if list(req.questions)[j] in routes:
                        probs[i + j, : len(p)] = p
            i += len(req.questions)
        if i != len(panel.y):
            raise ValueError("Incomplete early-exit evaluation")
    return probs


def check(results):
    def hits(section, source):
        return results[section]["sources"][source]["fitted"]["correct"]

    def retained(pair):
        return pair["fitted"]["correct"] >= pair["baseline"]["correct"]

    confirm = results["confirm"]
    panel = results["audit"]
    wildlife = panel["sources"]["wildlife-audit"]
    real = panel["sources"]["real-pdf"]
    return {
        "wildlife": wildlife["fitted"]["accuracy"] >= 0.5 and wildlife["accuracy_change_95"][0] > 0,
        "environment": hits("test", "ESC-10") >= 64,
        "text": retained(panel["text"]),
        "rendered": retained(panel["documents"]) and retained(confirm["documents"]),
        "real": retained(real)
        and real["fitted"]["accuracy"] >= 0.75
        and hits("test", "arXiv · PDF") >= 30,
        "digits": hits("confirm", "AudioMNIST") >= 378,
        "video": hits("confirm", "UCF101") >= 70,
        "ticket": hits("confirm", "AudioMNIST-ticket") >= 106,
        "receipt": panel["sources"]["mixed-receipts"]["fitted"]["accuracy"] >= 0.7,
    }


def by_question(panel, baseline, fitted):
    """Expose failures hidden by averaging different questions about the same evidence."""
    from collections import defaultdict

    from mmev.evaluation import metrics

    indices = defaultdict(list)
    for i, (source, name) in enumerate(panel.groups):
        indices[source, name].append(i)
    target = np.eye(baseline.shape[1])[panel.y.numpy()]
    return {
        f"{source}/{name}": {
            key: metrics(list(zip(p[rows], target[rows], strict=True)))
            for key, p in (("baseline", baseline), ("fitted", fitted))
        }
        for (source, name), rows in indices.items()
    }


def evaluate(args):
    root = args.data
    cache = root / "flagship/cache"
    model = MMev.from_pretrained(args.model_path)
    if not model.head.exits or model.head.active is None:
        raise ValueError("Expected v2 with trained audio exits")
    previous = None
    if args.compare_v1:
        v1 = PackedCheckpoint.read(args.compare_v1)
        current = PackedCheckpoint.read(args.model_path)
        if v1.format != "mmev-packed-v1" or any(
            v1.files[k] != current.files[k] for k in BACKBONE_FILES
        ):
            raise ValueError("Use a v1 checkpoint with identical backbone and processor files")
        previous = deepcopy(model.head)
        previous.load(args.compare_v1 / HEAD)
        if previous.active is not None or previous.exits:
            raise ValueError("Expected v1 decision tensors")
    if args.prepare:
        data.prepare(root, include_test=True)
    builders = {
        "test": (data.holdout, data.transfer_test),
        "confirm": (data.confirmation,),
        "audit": (audit,),
    }
    for name in FOLDERS:
        encode(
            model,
            getattr(data, name.removeprefix("extra_"))(
                root, **({"extra": True} if name.startswith("extra_") else {})
            ),
            cache / name,
        )
    for group in builders.values():
        for b in group:
            encode(model, b(root), cache / b.__name__)
    panels, ledger = load_panels(cache, FOLDERS + TEST + ("confirmation", "audit"))
    report = dict(ledger=ledger, model=model.info())
    if previous:
        report["v1_sha256"] = v1.files[HEAD]
    server = LocalServer(args.port) if args.port else None
    if server and server.info()["head_sha256"] != report["model"]["head_sha256"]:
        raise ValueError("Running server differs from checkpoint")
    for split, expected in (("test", 1958), ("confirm", 1234), ("audit", 2002)):
        p = panels[split]
        if len(p.y) != expected:
            raise ValueError(f"Unexpected number of {split} questions: {len(p.y)}")
        a = p.logits(model.head.original).softmax(1).numpy()
        items = (item for build in builders[split] for item in build(root))
        b = reference(model, p, items)
        section = compare_predictions(p, a, b, subsets=cohorts(p))
        section["by_question"] = by_question(p, a, b)
        if previous:
            old = (
                (
                    p.logits(previous.weight.detach(), previous.original, previous.support)
                    / previous.temperature
                )
                .softmax(1)
                .numpy()
            )
            section["v1_comparison"] = compare_predictions(p, old, b, subsets=cohorts(p))
            section["v1_by_question"] = by_question(p, old, b)
        section.update(requests=p.requests, questions=expected)
        report[split] = section
        for name, r in {**section, **section["sources"]}.items():
            if isinstance(r, dict) and "baseline" in r:
                print(
                    split,
                    name,
                    r["baseline"]["correct"],
                    r["fitted"]["correct"],
                    r["fitted"]["questions"],
                    flush=True,
                )
        if split == "audit" and args.save_reference:
            save_reference(args.save_reference, audit(root), b, report["model"])
        if server and split == "audit":
            del model
            report["serving"] = replay(server, audit(root), b)
            if server.info()["head_sha256"] != report["model"]["head_sha256"]:
                raise ValueError("Running server changed")
    report["criteria"] = check(report)
    if server:
        s = report["serving"]
        report["criteria"]["serving"] = (
            s["changed_top_choices"] == 0 and s["max_probability_delta"] < 1e-4
        )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(".cache/flagship-data"))
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument(
        "--save-reference",
        type=Path,
        help="Private predictions for a later API replay without a second backbone",
    )
    parser.add_argument(
        "--compare-v1", type=Path, help="Optionally score a v1 head on the same inputs"
    )
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="Fail after writing the report if a measured criterion failed",
    )
    args = parser.parse_args()
    if args.save_reference and (
        args.save_reference.exists() or args.save_reference.resolve() == args.report.resolve()
    ):
        parser.error("Choose a new reference path separate from the report")
    if args.report.exists():
        parser.error("Choose a new report path")
    result = evaluate(args)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(result["criteria"])
    if args.require_pass and not all(result["criteria"].values()):
        raise SystemExit("Candidate did not meet every measured criterion")
