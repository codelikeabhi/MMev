"""Frozen, class-balanced sample of the 10,000 CIFAR-10 test images.

Krizhevsky, Nair and Hinton, https://www.cs.toronto.edu/~kriz/cifar.html
https://huggingface.co/datasets/uoft-cs/cifar10 lists the license as unknown.
Keep the source data in a private cache. Pretraining exposure is unknown.
"""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

REVISION = "0b2714987fa478483af9968de7c934580d0bb9a2"
URL = (
    f"https://huggingface.co/datasets/uoft-cs/cifar10/resolve/{REVISION}/"
    "plain_text/test-00000-of-00001.parquet?download=true"
)
SHA256 = "841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de"


def priority(index):
    return hashlib.sha256(f"mmev-vision-v1/{index}".encode()).digest()


def build(cache: Path) -> list[dict]:
    """Select the ten lowest hash ranks per class before running inference."""
    import pyarrow.parquet as pq

    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "test.parquet"
    if path.exists():
        payload = path.read_bytes()
    else:
        with urlopen(URL, timeout=90) as source:
            payload = source.read(24_000_000)
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected CIFAR-10 test file")
    if not path.exists():
        path.write_bytes(payload)
    table = pq.read_table(path)
    labels = table["label"].to_pylist()
    classes = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["label"][
        "names"
    ]
    selected = []
    for category in range(len(classes)):
        indices = [i for i, label in enumerate(labels) if label == category]
        selected.extend(sorted(indices, key=priority)[:10])

    rows = []
    for i in sorted(selected):
        filename = f"{i:05}.png"
        (cache / filename).write_bytes(table["img"][i]["bytes"].as_py())
        rows.append(
            {
                "source": "cifar10",
                "id": f"cifar10/test/{i}",
                "files": [filename],
                "questions": {
                    "classify": {
                        "type": "choice",
                        "instructions": "What is the main subject in this image?",
                        "criteria": dict.fromkeys(classes),
                        "label": classes[labels[i]],
                    }
                },
            }
        )
    return rows
