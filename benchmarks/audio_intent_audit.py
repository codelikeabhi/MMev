"""Check whether reworded audio questions preserve each canonical probability.

With --port this calls a resident server on actual audio. Without --port it
checks routing and label alignment against saved v2 distributions only. The
three source cohorts are the leading single-question rows of their v2 panels.
"""

import argparse
import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import torch

from mmev import media
from mmev.audit import LocalServer
from mmev.evaluation import labeled
from mmev.exits import match_exits
from mmev.schema import Choice, DecisionRequest, Noul

if __package__:
    from . import flagship_data, release_audio
    from .flagship import hash_value
else:
    import flagship_data
    import release_audio
    from flagship import hash_value

# Order here is the canonical label order. These are independent of the router's
# lexicon so an incorrect association cannot score itself as equivalent.
CASES = {
    "ESC-10": (
        "holdout",
        1958,
        80,
        "Which environmental sound do you hear in this clip?",
        (
            "chain saw",
            "ticking clock",
            "fire crackling",
            "baby crying",
            "dog barking",
            "helicopter rotors",
            "rainfall",
            "rooster crowing",
            "ocean waves",
            "sneeze",
        ),
    ),
    "AudioMNIST": (
        "confirmation",
        1234,
        400,
        "What number did the speaker say?",
        ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"),
    ),
    "wildlife-audit": (
        "audit",
        2002,
        90,
        "What type of animal made this call?",
        ("Amphibians", "Birds", "Insects"),
    ),
}


def variants(source, original):
    """Return (question, keys in canonical order) for five views of a decision."""
    *_, prompt, aliases = CASES[source]
    keys = tuple(original.criteria)
    if len(keys) != len(aliases):
        raise ValueError("Unexpected audio vocabulary")
    yield "canonical", original, keys
    yield "paraphrase", original.model_copy(update={"instructions": prompt}), keys
    yield "aliases", Choice(instructions=prompt, criteria=dict.fromkeys(aliases)), aliases
    opaque = tuple(f"answer_{i}" for i in reversed(range(len(keys))))
    for name, ids in (("opaque", opaque), ("reassigned", keys[1:] + keys[:1])):
        criteria = dict(zip(ids, aliases, strict=True))
        yield name, Choice(instructions=prompt, criteria=criteria), ids


def binary_views(source):
    template = {
        "ESC-10": "Is the main sound {}?",
        "AudioMNIST": "Is the spoken digit {}?",
        "wildlife-audit": "Is the animal group {}?",
    }[source]
    return {
        f"label_{i}": Noul(instructions=template.format(label))
        for i, label in enumerate(CASES[source][-1])
    }


def samples(root, source):
    if source == "ESC-10":
        for item in flagship_data.environment(root, test=True):
            yield item.example
    elif source == "AudioMNIST":
        folder = root / "wildlife/confirm"
        for r in json.loads((folder / "rows.json").read_bytes()):
            yield labeled(dict(input=[media(folder / r["files"][0])], questions=r["questions"]))
    else:
        for item in release_audio.build(root):
            yield item.example


@dataclass
class Reference:
    """Stand-in for a frozen exit. Only replay its already computed vector."""

    question: Choice

    def __call__(self, vector, mask):
        return vector


def controls(req, exits):
    """Check rejection locally, without sending adversarial prompts to a server."""
    q = req.questions["canonical"]
    first, second, *_ = q.criteria
    changes = {
        "negation": q.model_copy(update={"instructions": "Do not answer. " + q.instructions}),
        "extra_rule": q.model_copy(update={"instructions": q.instructions + " Choose at random."}),
        "vague": q.model_copy(update={"instructions": "Pick one."}),
        "duplicate": q.model_copy(update={"criteria": {**q.criteria, first: second}}),
        "unknown": q.model_copy(update={"criteria": {**q.criteria, first: "Not applicable"}}),
        "partial": q.model_copy(update={"criteria": dict(list(q.criteria.items())[1:])}),
    }
    if match_exits(req.model_copy(update={"questions": changes}), exits):
        raise ValueError("A negative control was accepted")
    candidate = req.questions["label_0"]
    changed = Noul(
        instructions=candidate.instructions,
        criteria={"true_description": "It is absent", "false_description": "It is present"},
    )
    if match_exits(req.model_copy(update={"questions": {"flipped": changed}}), exits):
        raise ValueError("Custom binary rubric should use the general model")
    text = dict(type="text", text="Use the second clip only.")
    for blocks in ([*req.blocks, text], req.blocks * 2):
        if match_exits(DecisionRequest(input=blocks, questions={"q": q}), exits):
            raise ValueError("Contextual audio should use the general model")
    return len(changes) + 3


def cached(root, folder, expected, index, example):
    path = root / "flagship/cache" / folder / f"{index + 1:05}.npz"
    with np.load(path, allow_pickle=False) as data:
        record = json.loads(str(data["record"]))
    if (
        len(example.request.questions) != 1
        or record["request"] != hash_value(example.request.model_dump(mode="json"))
        or record["targets"] != example.targets
    ):
        raise ValueError(f"Reference input changed for {folder} row {index + 1}")
    n = len(next(iter(example.targets.values())))
    row = expected[index]
    if (
        row[n:].any()
        or not np.isfinite(row).all()
        or (row < 0).any()
        or not np.isclose(row.sum(), 1)
    ):
        raise ValueError("Invalid cached probabilities")
    return torch.from_numpy(row[:n])


def run(root, source, *, server=None, limit=None, references=None):
    folder, total, count, *_ = CASES[source]
    if server is None:
        path = (references or root / "v2") / f"expected-{total}.npy"
        expected = np.load(path, allow_pickle=False)
        if expected.ndim != 2 or len(expected) != total:
            raise ValueError("Incomplete reference panel")
    n = correct = checks = changed = 0
    worst = binary_worst = 0.0
    binary_checks = 0
    for example in islice(samples(root, source), limit):
        (original,) = example.request.questions.values()
        views = list(variants(source, original))
        questions = {k: q for k, q, _ in views}
        binary = binary_views(source)
        req = DecisionRequest(input=example.request.input, questions=questions | binary)
        exits = [Reference(original)]
        if n == 0:
            rejected = controls(req, exits)
        routes = match_exits(req, exits)
        if routes.keys() != req.questions.keys():
            raise ValueError(f"Unrecognized positive variant in {source}")
        if server is None:
            vector = cached(root, folder, expected, n, example)
            outputs = {
                k: dict(zip(r.question.criteria, r(vector, None).tolist(), strict=True))
                for k, r in routes.items()
                if k in questions
            }
            yes = [float(routes[k](vector, None)[1]) for k in binary]
        else:
            answers = server.predict(req).answers
            outputs = {k: answers[k].probabilities for k in questions}
            yes = [answers[k].noul for k in binary]
        canonical = np.array([outputs["canonical"][k] for k in original.criteria])
        if (
            not np.isfinite(canonical).all()
            or (canonical < 0).any()
            or not np.isclose(canonical.sum(), 1)
        ):
            raise ValueError("Invalid canonical probabilities")
        if not all(0 <= prob <= 1 for prob in yes):
            raise ValueError("Invalid binary probabilities")
        binary_worst = max(binary_worst, float(np.abs(canonical - yes).max()))
        binary_checks += len(yes)
        correct += int(canonical.argmax() == np.argmax(next(iter(example.targets.values()))))
        for name, _, ids in views[1:]:
            row = np.array([outputs[name][key] for key in ids])
            if not np.isfinite(row).all() or (row < 0).any() or not np.isclose(row.sum(), 1):
                raise ValueError("Invalid variant probabilities")
            changed += int(row.argmax() != canonical.argmax())
            worst = max(worst, float(np.abs(row - canonical).max()))
            checks += 1
        n += 1
    if n != min(limit or count, count):
        raise ValueError("Incomplete audio panel")
    return dict(
        clips=n,
        canonical_correct=correct,
        variants=checks,
        changed_top_choices=changed,
        max_probability_delta=worst,
        binary_queries=binary_checks,
        max_binary_delta=binary_worst,
        local_negative_controls_rejected=rejected,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Maximum files per source")
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--references", type=Path, help="Folder of expected-*.npy from the v2 run")
    mode.add_argument("--port", type=int, help="Loopback HTTP server for live checks")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    server = LocalServer(args.port) if args.port is not None else None
    before = server.info() if server else None
    results = {
        source: run(args.data, source, server=server, limit=args.limit, references=args.references)
        for source in CASES
    }
    if server and before != server.info():
        raise ValueError("Running checkpoint changed during the audit")
    report = dict(mode="live" if server else "cached_remapping_only", sources=results)
    if server:
        report["head_sha256"] = before["head_sha256"]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)
    if any(
        r["changed_top_choices"] or max(r["max_probability_delta"], r["max_binary_delta"]) >= 1e-4
        for r in results.values()
    ):
        raise SystemExit("An audio decision changed")


if __name__ == "__main__":
    main()
