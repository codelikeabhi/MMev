"""Source-grouped examples for the packed Gemma readout. Keep source files local."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from mmev import media
from mmev.benchmarks import transfer_example
from mmev.evaluation import Example, labeled


@dataclass
class Item:
    split: str
    source: str
    group: str
    example: Example


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected source bytes for {path.name}")
    return path


def text_cases(root: Path, *, confirm=False, extra=False, transfer=False):
    """Sample clean, representable question groups from Kev's decision-v2."""
    partitions = (
        ("train", "06aa8aa3b50a093fd24eb6899ef83159da94c669f1d6b0b90d9b1a1c083451d9"),
        ("calibration", "a41dc98443d1dd168e8d4325c37e462b4a863543f0f4bf009033fff528e8ef41"),
    )
    if confirm:
        partitions = (("test", "cd7d129a84232e0c7a4e92b4840a6dfe14c8bb93c5d1904b526fa8c085325d2d"),)
    if transfer:
        partitions = (
            ("development", "10e5a72102b844a167ade94c60cf4556cc63950b2ded17fb87bf96028cb557f1"),
        )
    for source, checksum in partitions:
        if extra and source == "calibration":
            continue
        path = (
            checked(root / "bench/kev-decision-v2-test.jsonl", checksum)
            if confirm
            else checked(root / "external" / f"decision-v2-{source}.jsonl", checksum)
        )
        buckets = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            meta = row["_meta"]
            if meta["source"] == "banking77" or meta["variant"] != "clean":
                continue
            bucket = buckets.setdefault(meta["source"], {})
            bucket.setdefault(meta["group_id"], []).append(row)
        for family, groups in sorted(buckets.items()):

            def rank(key):
                return hashlib.sha256(("mmev-v1/" + key).encode()).digest()

            keys = sorted(groups, key=rank)
            if transfer:
                keys = keys[:80]
            elif extra:
                # Disjoint from v1, including the groups used for model selection.
                keys = keys[16:80] if confirm else keys[40:168]
            else:
                keys = keys[: (16 if confirm else 40 if source == "train" else 8)]
            for i, key in enumerate(keys):
                split = "calibration" if source == "calibration" else "dev" if i >= 32 else "train"
                if extra:
                    split = "audit" if confirm else "dev" if i >= 96 else "train"
                if transfer:
                    split = "transfer"
                for row in groups[key]:
                    for q in row["questions"].values():
                        if isinstance(q["instructions"], dict):
                            q["instructions"] = json.dumps(q["instructions"], ensure_ascii=False)
                        if q["type"] == "choice":
                            q["criteria"] = {
                                k: json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v
                                for k, v in q["criteria"].items()
                            }
                    yield Item(
                        "confirm" if confirm and not extra else split,
                        "kev-" + family,
                        key,
                        transfer_example(row),
                    )


def choice(question, keys, label):
    return dict(type="choice", instructions=question, criteria=dict.fromkeys(keys), label=label)


def binary(question, label):
    return dict(type="noul", instructions=question, label=label)


def digits(root: Path):
    from fresh_motion import SPEAKERS, audio

    folder = root / "fresh/motion"
    for row in audio(folder, training=True):
        speaker = row["group_id"]
        split = {SPEAKERS[-1]: "calibration", SPEAKERS[-2]: "dev"}.get(speaker, "train")
        questions = row["questions"]
        label = questions["classify"]["label"]
        questions["even"] = binary("Is the spoken digit even?", int(label) % 2 == 0)
        yield Item(
            split,
            "FSDD",
            speaker,
            labeled(dict(input=[media(folder / row["files"][0])], questions=questions)),
        )


def environment(root: Path, *, test=False):
    from esc10 import DIGEST, check_split

    from mmev.benchmarks import _records, _sound

    folder = root / "bench"
    rows = _records("esc10", folder, esc_fold=None)
    check_split(rows)
    fingerprint = hashlib.sha256()
    for row in rows:
        fingerprint.update(bytes.fromhex(digest(folder / row["filename"])))
    if fingerprint.hexdigest() != DIGEST:
        raise ValueError("Unexpected ESC-10 bytes")
    criteria = {r["category"]: r["category"].replace("_", " ") for r in rows}
    for row in rows:
        split = ("train", "train", "dev", "calibration", "test")[int(row["fold"]) - 1]
        if (split == "test") == test:
            yield Item(split, "ESC-10", row["src_file"], _sound(row, criteria, folder))


def images(root: Path, *, extra=False):
    import pyarrow.parquet as pq

    path = checked(
        root / "flagship/cifar-train.parquet",
        "8428b53a88a11ac374111006708df51469e315a22ac6d66470afd9c78d2ae883",
    )
    table = pq.read_table(path)
    classes = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"][
        "names"
    ]
    labels = table["label"].to_pylist()
    for category, label in enumerate(classes):
        ids = [j for j, y in enumerate(labels) if y == category]
        for i, idx in enumerate(ids[32:108] if extra else ids[:32]):
            split = "train" if extra or i < 24 else "dev" if i < 28 else "calibration"
            file = path.parent / "sample.png"
            file.write_bytes(table["img"][idx]["bytes"].as_py())
            animal = label in {"bird", "cat", "deer", "dog", "frog", "horse"}
            questions = dict(
                classify=choice("What is the main subject in this image?", classes, label),
                animal=binary("Is the primary subject an animal?", animal),
                category=choice(
                    "Select the broad category.",
                    ["living creature", "vehicle"],
                    "living creature" if animal else "vehicle",
                ),
            )
            yield Item(
                split,
                "cifar10",
                f"train/{idx}",
                labeled(dict(input=[media(file)], questions=questions)),
            )


def actions(root: Path, *, confirm=False, audit=False):
    import tarfile

    from fresh_motion import ACTIONS, _clip

    archive = checked(
        root / "fresh/motion/ucf101.tar.gz",
        "e9fcc76af48d320be88c5265f2e0576ecd615956976f6ce4742fdf2b042b71eb",
    )
    with tarfile.open(archive) as videos:
        names = sorted(n for n in videos.getnames() if n.endswith(".avi"))

        def group(n):
            return Path(n).name.rsplit("_", 1)[0]

        excluded = {group(n) for n in names if "/test/" in n}
        for action, label in ACTIONS.items():
            groups = {}
            for name in names:
                if (
                    name.startswith(f"UCF101_subset/train/{action}/v_")
                    and group(name) not in excluded
                ):
                    groups.setdefault(group(name), name)
            if len(groups) < (18 if audit else 12):
                raise ValueError(f"Too few independent groups for {action}")
            cohort = slice(12, 18) if audit else slice(8, 12) if confirm else slice(8)
            for i, (key, name) in enumerate(list(groups.items())[cohort]):
                split = "train" if i < 5 else "dev" if i < 7 else "calibration"
                path = root / ("flagship/audit.avi" if audit else "flagship/sample.avi")
                with videos.extractfile(name) as clip:
                    _clip(clip.read(), path)
                q = choice(
                    "Which action is shown in the video? Choose the most specific matching action.",
                    ACTIONS.values(),
                    label,
                )
                alternate = list(ACTIONS.values())[(list(ACTIONS).index(action) + 1) % len(ACTIONS)]
                propose = label if i % 2 == 0 else alternate
                questions = dict(
                    classify=q,
                    verify=binary(f"Does this show {propose.lower()}?", propose == label),
                )
                yield Item(
                    "audit" if audit else "confirm" if confirm else split,
                    "UCF101",
                    key,
                    labeled(dict(input=[media(path)], questions=questions)),
                )


def card(heading, field, reference, *, pdf=False):
    """Deterministic, generated evidence. No targets or class IDs in file metadata."""
    import base64
    import io
    import time

    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (480, 245), "white")
    canvas = ImageDraw.Draw(image)
    canvas.rectangle((0, 0, 480, 58), fill="#172939")
    canvas.text((24, 12), heading, font=ImageFont.load_default(28), fill="white")
    canvas.text((24, 88), field, font=ImageFont.load_default(38), fill="#152535")
    canvas.line((24, 178, 456, 178), fill="#c0c9c9", width=2)
    canvas.text((24, 191), reference, font=ImageFont.load_default(23), fill="#364352")
    out = io.BytesIO()
    if pdf:
        epoch = time.gmtime(946684800)
        image.save(out, "PDF", creationDate=epoch, modDate=epoch, resolution=95)
    else:
        image.save(out, "PNG")
    return dict(
        type="document" if pdf else "image",
        mime_type="application/pdf" if pdf else "image/png",
        data=base64.b64encode(out.getvalue()).decode("ascii"),
    )


def payments(root: Path, *, test=False):
    """Each document and each receipt occurs with both a matching and mismatching partner."""
    import itertools
    import random

    rng = random.Random(314)
    for i in range(64):
        split = "train" if i < 32 else "dev" if i < 40 else "calibration" if i < 48 else "test"
        low, high = sorted(rng.sample(range(35, 980), 2))
        if (split == "test") != test:
            continue
        code = f"Order {300 + i}"
        for due, paid in itertools.product((low, high), repeat=2):
            if test:
                bill = card("Account Statement", f"USD {due}.00", code, pdf=True)
                payment = f"order,amount_received_usd\n{300 + i},{paid}.00"
            else:
                bill = card("Invoice", f"Total due: ${due}.00", code, pdf=True)
                payment = json.dumps({"order": 300 + i, "amount_paid_usd": paid})
            status = 1 + (paid > due) - (paid < due)
            levels = ["Underpaid", "Paid in full", "Overpaid"]
            questions = dict(
                match=binary("Did the customer pay exactly the amount owed?", due == paid),
                status=choice(
                    "How does the payment compare with the total on the document?",
                    levels,
                    levels[status],
                ),
                coverage=dict(
                    type="score",
                    instructions="Rate the payment amount relative to the amount due.",
                    criteria=[
                        "Below the amount due",
                        "Equal to the amount due",
                        "Above the amount due",
                    ],
                    label=status,
                ),
            )
            blocks = [bill, dict(type="text", text=payment)]
            yield Item(
                split,
                "statements" if test else "invoices",
                code,
                labeled(dict(input=blocks, questions=questions)),
            )


def sensors(root: Path):
    """Balance each side independently so either input on its own is uninformative."""
    import itertools
    import random

    rng = random.Random(8492)
    for i in range(48):
        split = "train" if i < 32 else "dev" if i < 40 else "calibration"
        a, b, c, d = rng.sample(range(1, 99), 4)
        code = f"Site {700 + i}"
        for first, second in itertools.product((-a, b), (-c, d)):
            chart = card("Surface Temperature", f"{first} degrees C", code)
            row = json.dumps({"station": 700 + i, "other_reading_celsius": second})
            same = first * second > 0
            questions = dict(
                same=choice(
                    "Do the two readings have the same sign (both positive or both negative)?",
                    ["Same", "Different"],
                    "Same" if same else "Different",
                ),
                cross=binary("Is one reading above zero and the other below zero?", not same),
                sign=binary("Is the temperature shown in the picture negative?", first < 0),
            )
            yield Item(
                split,
                "sensors",
                code,
                labeled(dict(input=[chart, dict(type="text", text=row)], questions=questions)),
            )


def paired_audio(root: Path, *, test=False, confirm=False):
    """Pair two different real utterances with both possible visual transcriptions."""
    from fresh_motion import SPEAKERS, audio

    if test or confirm:
        folder = root / ("wildlife/confirm" if confirm else "wildlife/digits")
        rows = json.loads((folder / "rows.json").read_text())
    else:
        folder = root / "fresh/motion"
        rows = audio(folder, training=True)
    speakers = {}
    for row in rows:
        by_digit = speakers.setdefault(row["group_id"], {})
        by_digit.setdefault(row["questions"]["classify"]["label"], row["files"][0])
    for speaker, recordings in sorted(speakers.items()):
        split = (
            "confirm"
            if confirm
            else "test"
            if test
            else {SPEAKERS[-1]: "calibration", SPEAKERS[-2]: "dev"}.get(speaker, "train")
        )
        for start in range(1) if confirm else range(2) if test else range(5):
            first = (start + int(speaker)) % 10 if test or confirm else start
            pair = (str(first), str((first + 5) % 10))
            for spoken in pair:
                for printed in pair:
                    scan = card("Ticket", f"Digit: {printed}", f"Reference {speaker}-{start}")
                    if confirm:
                        scan = card(
                            "Gate pass", f"Platform {printed}", f"Passenger {int(speaker) + 112}"
                        )
                    blocks = [scan, media(folder / recordings[spoken])]
                    same = spoken == printed
                    questions = dict(
                        matching=choice(
                            "Does the spoken digit agree with the digit on the ticket?",
                            ["Different", "Same"],
                            "Same" if same else "Different",
                        ),
                        agrees=binary(
                            "Is the number on the ticket the same as the number in the audio?", same
                        ),
                    )
                    if confirm:
                        questions = dict(
                            agrees=binary(
                                "Does the recording say the platform number displayed on the pass?",
                                same,
                            )
                        )
                    yield Item(
                        split,
                        "AudioMNIST-ticket" if test or confirm else "FSDD-ticket",
                        speaker,
                        labeled(dict(input=blocks, questions=questions)),
                    )


def render_paper(ex):
    """Render one text example without passing its labels to the renderer."""
    import base64
    import io
    import textwrap
    import time

    from PIL import Image, ImageDraw, ImageFont

    body = ex.request.blocks[0].text
    lines = textwrap.wrap(body, width=45)
    if len(lines) > 17:
        return None
    image = Image.new("RGB", (840, 860), "white")
    canvas = ImageDraw.Draw(image)
    canvas.multiline_text(
        (36, 52), "\n".join(lines), font=ImageFont.load_default(29), fill="#131a1e", spacing=9
    )
    buf = io.BytesIO()
    epoch = time.gmtime(946684800)
    image.save(buf, "PDF", creationDate=epoch, modDate=epoch)
    block = dict(
        type="document",
        mime_type="application/pdf",
        data=base64.b64encode(buf.getvalue()).decode("ascii"),
    )
    from mmev.schema import DecisionRequest

    req = DecisionRequest(input=[block], questions=ex.request.questions)
    return Example(req, ex.targets)


def paper_cases(root: Path, *, confirm=False, extra=False, transfer=False):
    """Render existing training questions as a second view, preserving original groups."""
    for item in text_cases(root, confirm=confirm, extra=extra, transfer=transfer):
        if item.source not in {"kev-trec", "kev-agnews", "kev-sst5"}:
            continue
        example = render_paper(item.example)
        if example is not None:
            yield Item(item.split, "pdf-" + item.source, item.group, example)


def holdout(root: Path):
    """Use one matched set after the checkpoint has been frozen."""
    from fresh_events import build as events

    yield from environment(root, test=True)
    for folder in (
        "fresh/vision",
        "fresh/motion",
        "fresh/recent",
        "fresh/sounds",
        "fresh/documents",
        "fresh/clips",
        "wildlife/digits",
        "fresh/october",
    ):
        directory = root / folder
        if folder == "fresh/october":
            rows = [r for r in events(directory, october=True) if len(r["files"]) == 2]
        else:
            rows = json.loads((directory / "rows.json").read_text(encoding="utf-8"))
        for row in rows:
            if row["source"] == "FSDD" or row["source"] == "arXiv · text":
                continue
            request = dict(
                input=[media(directory / f) for f in row["files"]], questions=row["questions"]
            )
            yield Item("test", row["source"], row.get("group_id", row["id"]), labeled(request))
    yield from paired_audio(root, test=True)
    yield from payments(root, test=True)


def transfer_test(root: Path):
    from mmev.benchmarks import _records

    for r in _records("kev-transfer-test", root / "bench"):
        yield Item(
            "test", "transfer-" + r["_meta"]["source"], r["_meta"]["group_id"], transfer_example(r)
        )


def confirmation(root: Path):
    """Additional subjects, pictures, video groups and decision-v2 examples."""
    for subdir in ("confirm", "extra"):
        folder = root / "wildlife" / subdir
        for row in json.loads((folder / "rows.json").read_text()):
            blocks = [media(folder / f) for f in row["files"]]
            yield Item(
                "confirm",
                row["source"],
                row["group_id"],
                labeled(dict(input=blocks, questions=row["questions"])),
            )
    yield from text_cases(root, confirm=True)
    yield from paper_cases(root, confirm=True)
    yield from test_images(root)
    yield from actions(root, confirm=True)
    yield from paired_audio(root, confirm=True)


def test_images(root: Path, *, audit=False, transfer=False):
    import pyarrow.parquet as pq
    from fresh_vision import SHA256, priority

    table = pq.read_table(checked(root / "fresh/vision/test.parquet", SHA256))
    classes = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"][
        "names"
    ]
    labels = table["label"].to_pylist()
    for category, label in enumerate(classes):
        ids = sorted((i for i, y in enumerate(labels) if y == category), key=priority)
        for idx in ids[50:110] if transfer else ids[30:50] if audit else ids[10:30]:
            file = root / ("flagship/audit.png" if audit else "flagship/confirmation.png")
            file.write_bytes(table["img"][idx]["bytes"].as_py())
            question = choice("What is the main subject in this image?", classes, label)
            yield Item(
                "transfer" if transfer else "audit" if audit else "confirm",
                "cifar10",
                f"test/{idx}",
                labeled(dict(input=[media(file)], questions=dict(classify=question))),
            )


def prepare(root: Path, include_test: bool):
    """Optional source downloads. Never include the dataset cache in the checkpoint."""
    from importlib import import_module
    from urllib.request import urlopen

    from fresh_motion import UCF, _archive
    from fresh_vision import URL

    from mmev.benchmarks import KEV, _records, _sound

    for path in ("external", "flagship", "bench", "fresh/motion"):
        (root / path).mkdir(parents=True, exist_ok=True)

    def fetch(path, url):
        if not path.exists():
            with urlopen(url, timeout=180) as r:
                path.write_bytes(r.read())

    for part in ("train", "calibration"):
        fetch(root / "external" / f"decision-v2-{part}.jsonl", f"{KEV}/decision-v2/{part}.jsonl")
    fetch(root / "flagship/cifar-train.parquet", URL.replace("test-00000", "train-00000"))
    _archive(
        root / "fresh/motion/ucf101.tar.gz",
        f"https://huggingface.co/datasets/sayakpaul/ucf101-subset/resolve/{UCF}/UCF101_subset.tar.gz",
        "e9fcc76af48d320be88c5265f2e0576ecd615956976f6ce4742fdf2b042b71eb",
    )
    rows = _records("esc10", root / "bench", esc_fold=None)
    criteria = {r["category"]: r["category"] for r in rows}
    for row in rows:
        _sound(row, criteria, root / "bench")
    if not include_test:
        return
    fetch(root / "bench/kev-decision-v2-test.jsonl", f"{KEV}/decision-v2/test.jsonl")
    for name in ("vision", "motion", "recent", "sounds", "documents", "clips"):
        folder = root / "fresh" / name
        rows = import_module("fresh_" + name).build(folder)
        (folder / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
    import spoken_test
    import wildlife_confirm

    for name, builder in (
        ("digits", spoken_test.build),
        ("confirm", spoken_test.build_confirmation),
        ("extra", wildlife_confirm.build),
    ):
        folder = root / "wildlife" / name
        folder.mkdir(parents=True, exist_ok=True)
        rows = builder(folder)
        (folder / "rows.json").write_text(json.dumps(rows), encoding="utf-8")
