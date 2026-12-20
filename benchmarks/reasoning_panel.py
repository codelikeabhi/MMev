"""Independent multiple-choice diagnostics from three published English test sets.

The files stay in a private cache. Only the state, instructions and original alternatives
enter a request. See AQuA-RAT (Ling et al., 2017, Apache 2.0), LogiQA (Liu et al., 2020,
no explicit upstream license found), and ARC-Challenge (Clark et al., 2018, CC BY-SA 4.0
on the AllenAI dataset card). These subsets support diagnostics only.
"""

import hashlib
import io
import json
from pathlib import Path

from mmev.benchmarks import pinned_data
from mmev.evaluation import labeled

SOURCES = {
    "aqua": (
        "https://raw.githubusercontent.com/google-deepmind/AQuA/"
        "26b64ed1f22208c6742f47df547dfd65088ec30d/test.json",
        "de41581881ef95c5588c44ddc701c77fd480839241dd422a0d181262af24520c",
    ),
    "logiqa": (
        "https://raw.githubusercontent.com/lgw863/LogiQA-dataset/"
        "ff6c4cbca47627b3ac2da94a29fa28204a167b41/Test.txt",
        "359acb78c37802208f7fde9e2f6574b8526527c63d6a336f90a53f1932cb4701",
    ),
    "arc": (
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/"
        "210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/test-00000-of-00001.parquet",
        "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    ),
}
PROMPT = "Which option correctly answers the question?"


def arc_rows(data):
    import pyarrow.parquet as pq

    return pq.read_table(io.BytesIO(data)).to_pylist()


def parse(source, data):
    if source == "arc":
        for row in arc_rows(data):
            choices = row["choices"]
            if choices["label"] == list("ABCD"):
                yield row["question"], PROMPT, choices["text"], row["answerKey"]
    elif source == "aqua":
        for line in data.splitlines():
            row = json.loads(line)
            if [s[:2] for s in row["options"]] == [k + ")" for k in "ABCDE"]:
                yield row["question"], PROMPT, [s[2:] for s in row["options"]], row["correct"]
    elif source == "logiqa":
        lines = data.decode().splitlines()
        if len(lines) % 8:
            raise ValueError("Incomplete LogiQA record")
        for i in range(0, len(lines), 8):
            blank, key, context, question, *choices = lines[i : i + 8]
            # Some records repeat or reorder letters, making the letter/position key ambiguous.
            if not blank and [s[:2] for s in choices] == [k + "." for k in "ABCD"]:
                yield context, question, [s[2:] for s in choices], key.upper()
    else:
        raise ValueError("Unknown source")


def normalize(text):
    return " ".join(text.split()).casefold()


def select(source, records, count=48):
    """Rank unique contexts without looking at labels, retaining the first eligible item."""
    items = {}
    for context, instruction, choices, key in records:
        normalized = normalize(context)
        distinct = {normalize(s) for s in choices}
        if (
            not normalized
            or not instruction.strip()
            or "" in distinct
            or len(distinct) != len(choices)
        ):
            continue
        group = hashlib.sha256(("mmev-reasoning-v1/" + normalized).encode()).hexdigest()
        criteria = dict(zip("ABCDE"[: len(choices)], (s.strip() for s in choices), strict=True))
        items.setdefault(group, (context, instruction, criteria, key))
    if len(items) < count:
        raise ValueError(f"Not enough unique {source} contexts")
    for group in sorted(items)[:count]:
        context, instruction, criteria, key = items[group]
        question = {
            "type": "choice",
            "instructions": instruction,
            "criteria": criteria,
            "label": key,
        }
        yield source, group, labeled({"input": context, "questions": {"q": question}})


def cases(root=Path(".local")):
    """Yield (source, stable_group_id, Example). Requires the flagship extra for ARC."""
    seen = set()
    for source, (url, digest) in SOURCES.items():
        data = pinned_data(source, Path(root) / "reasoning", url, digest)
        for name, group, example in select(source, parse(source, data)):
            if group in seen:
                raise ValueError("Repeated reasoning context across sources")
            seen.add(group)
            yield name, group, example
