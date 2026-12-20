"""Fresh image-only PDFs from the original AG News, TREC and SST-5 test splits.

Exclude all four Kev decision-v2 partitions used by v2/v3 (including unused
groups), Kev transfer-v4 evidence, and the three full source training files.
This is disjoint from those groups, not a claim of independence from pretraining.
Earlier standalone text evaluations used the AG News and TREC test corpora.

Keep 1–480 characters of printable ASCII after collapsing whitespace. Compare
normalized strings after decoding HTML, case folding and stripping punctuation.
Rank by SHA-256 of "mmev/document-panel/1/" + original group. Take 80 per
family in label round-robin order, redistributing exhausted TREC classes.
Use a common landscape page layout and the modal clean training question
schema per task. AG News gets two additional one-vs-rest questions selected
by group hash, independently of its label. Count the three answers together
for resampling. These are rendered examples, not original scanned documents.
"""

import base64
import hashlib
import html
import io
import json
import re
import textwrap
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

from mmev.benchmarks import KEV, SUITES, pinned_data
from mmev.evaluation import labeled

KEV_SPLITS = {
    "train": "06aa8aa3b50a093fd24eb6899ef83159da94c669f1d6b0b90d9b1a1c083451d9",
    "calibration": "a41dc98443d1dd168e8d4325c37e462b4a863543f0f4bf009033fff528e8ef41",
    "development": "10e5a72102b844a167ade94c60cf4556cc63950b2ded17fb87bf96028cb557f1",
    "test": "cd7d129a84232e0c7a4e92b4840a6dfe14c8bb93c5d1904b526fa8c085325d2d",
}
TREC = "https://cogcomp.seas.upenn.edu/Data/QA/QC/"
SST5 = (
    "https://huggingface.co/datasets/SetFit/sst5/resolve/e51bdcd8cd3a30da231967c1a249ba59361279a3/"
)
NEWS = "https://huggingface.co/datasets/fancyzhx/ag_news/resolve/eb185aade064a813bc0b7f42de02595523103ca4/data/"
FILES = {
    "agnews": (
        (
            "ag_news-train.parquet",
            NEWS + "train-00000-of-00001.parquet?download=true",
            "fc508d6d9868594e3da960a8cfeb63ab5a4746598b93428c224397080c1f52ee",
        ),
        (
            "ag_news-test.parquet",
            NEWS + "test-00000-of-00001.parquet?download=true",
            "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
        ),
    ),
    "trec": (
        (
            "train_5500.label",
            TREC + "train_5500.label",
            "9e4c8bdcaffb96ed61041bd64b564183d52793a8e91d84fc3a8646885f466ec3",
        ),
        (
            "TREC_10.label",
            TREC + "TREC_10.label",
            "033f22c028c2bbba9ca682f68ffe204dc1aa6e1cf35dd6207f2d4ca67f0d0e8e",
        ),
    ),
    "sst5": (
        (
            "sst5-train.jsonl",
            SST5 + "train.jsonl",
            "46bde4fb5abc93ffbadfa9a9f67de17c08a2f535cfb5756c59188d070434f433",
        ),
        (
            "sst5-test.jsonl",
            SST5 + "test.jsonl",
            "1384216112a34f3d70b6fa210762f3399bb080410c0456ac6e54a5cb413f04b2",
        ),
    ),
}
TOPICS = ("world", "sports", "business", "scitech")
TYPES = dict(
    ABBR="abbreviation",
    DESC="description",
    ENTY="entity",
    HUM="human",
    LOC="location",
    NUM="number",
)
PRIMARY = {"agnews": "topic", "trec": "answer_type", "sst5": "sentiment"}
GROUP_SHA256 = "d4bf3181a74fb4dd39eb6c8dd09616e9e1af7ba597aefeefbcbb7fa27ceea5a9"


def _records(root, family, *, test):
    name, url, expected = FILES[family][int(test)]
    path = root / "external" / name
    if not path.is_file():
        with urlopen(url, timeout=120) as response:
            data = response.read(32 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Unexpected download for {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected source bytes for {name}")
    if family == "agnews":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            for row in batch.to_pylist():
                yield row["text"], TOPICS[row["label"]]
    elif family == "trec":
        for line in path.read_text("latin1").splitlines():
            code, text = line.split(" ", 1)
            yield text, TYPES[code.split(":")[0]]
    else:
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            yield row["text"], row["label"]


def _key(text):
    clean = unicodedata.normalize("NFKC", html.unescape(text)).casefold()
    return hashlib.sha256(re.sub(r"[\W_]+", "", clean).encode()).digest()


def _rank(group):
    return hashlib.sha256(("mmev/document-panel/1/" + group).encode()).digest()


def _strings(state):
    if isinstance(state, str):
        yield state
    elif isinstance(state, (dict, list)):
        for part in state.values() if isinstance(state, dict) else state:
            yield from _strings(part)


def _exclude(root):
    groups, hashes, seen = set(), set(), set()
    counts = defaultdict(Counter)
    for split, checksum in KEV_SPLITS.items():
        data = pinned_data(
            f"decision-v2-{split}", root / "external", f"{KEV}/decision-v2/{split}.jsonl", checksum
        )
        for line in data.splitlines():
            row = json.loads(line)
            meta = row["_meta"]
            groups.add(meta["group_id"])
            hashes.add(meta["text_sha256"])
            seen.update(_key(s) for s in _strings(row["state"]))
            if split == "train" and meta["variant"] == "clean" and meta["source"] in PRIMARY:
                for name, spec in row["questions"].items():
                    question = {k: v for k, v in spec.items() if k not in ("src", "label")}
                    counts[name][json.dumps(question, sort_keys=True)] += 1
    for suite in ("kev-transfer-dev", "kev-transfer-test"):
        for line in pinned_data(suite, root / "bench", *SUITES[suite]).splitlines():
            seen.update(_key(s) for s in _strings(json.loads(line)["state"]))
    for family in FILES:
        seen.update(_key(text) for text, _ in _records(root, family, test=False))
    templates = {name: json.loads(c.most_common(1)[0][0]) for name, c in counts.items()}
    return groups, hashes, seen, templates


def _select(family, rows, groups, hashes, seen, count=80):
    buckets = defaultdict(list)
    for index, (text, label) in enumerate(rows):
        group = f"{family}/test/{index}"
        text = " ".join(text.split())
        if group in groups or hashlib.sha256(text.lower().encode()).hexdigest() in hashes:
            continue
        if not text.isascii() or not text.isprintable() or not 1 <= len(text) <= 480:
            continue
        if _key(text) not in seen:
            buckets[label].append((group, text, label))
    for pool in buckets.values():
        pool.sort(key=lambda row: _rank(row[0]), reverse=True)
    selected = []
    while len(selected) < count:
        before = len(selected)
        for label in sorted(buckets):
            while buckets[label]:
                item = buckets[label].pop()
                key = _key(item[1])
                if key not in seen:
                    seen.add(key)
                    selected.append(item)
                    break
            if len(selected) == count:
                break
        if before == len(selected):
            raise ValueError(f"Not enough disjoint examples for {family}")
    # File order must not reveal the round-robin label order.
    return sorted(selected, key=lambda row: _rank(row[0]))


def _render(text):
    page = Image.new("RGB", (1080, 800), "white")
    draw = ImageDraw.Draw(page)
    draw.rectangle((60, 56, 1020, 60), fill="#274655")
    draw.line((60, 740, 1020, 740), fill="#bbc7cd", width=2)
    font = ImageFont.load_default(30)
    content = textwrap.fill(text, width=52, break_on_hyphens=False)
    bounds = draw.multiline_textbbox((67, 108), content, font=font, spacing=14)
    if bounds[2] > 1020 or bounds[3] > 718:
        raise ValueError("Text would overflow the PDF")
    draw.multiline_text((67, 108), content, font=font, spacing=14, fill="#172229")
    out = io.BytesIO()
    epoch = time.gmtime(946684800)
    page.save(out, "PDF", creationDate=epoch, modDate=epoch, quality=94)
    return dict(
        type="document",
        mime_type="application/pdf",
        data=base64.b64encode(out.getvalue()).decode("ascii"),
    )


def _example(family, group, text, label, templates):
    name = PRIMARY[family]
    questions = {name: dict(templates[name], label=label)}
    if family == "agnews":
        for topic in sorted(TOPICS, key=lambda k: _rank(group + "/" + k))[:2]:
            key = "is_" + topic
            questions[key] = dict(templates[key], label=label == topic)
    return labeled(dict(input=[_render(text)], questions=questions))


def cases(root=Path(".local"), *, confirmation=False):
    """Yield (source, original group ID, Example) with one PDF per group."""
    groups, hashes, seen, templates = _exclude(root)
    panel = []
    for family in FILES:
        rows = _records(root, family, test=True)
        for group, text, label in _select(family, rows, groups, hashes, seen):
            panel.append((family, group, text, label))
    ids = "\n".join(sorted(row[1] for row in panel))
    if hashlib.sha256(ids.encode()).hexdigest() != GROUP_SHA256:
        raise ValueError("Document panel membership has changed")
    if confirmation:
        # Reserve additional source IDs until the Core configuration has been selected.
        panel = []
        for family, count in (("agnews", 40), ("trec", 200), ("sst5", 40)):
            rows = _records(root, family, test=True)
            for group, text, label in _select(family, rows, groups, hashes, seen, count):
                panel.append((family, group, text, label))
    for family, group, text, label in panel:
        yield "pdf-" + family, group, _example(family, group, text, label, templates)
