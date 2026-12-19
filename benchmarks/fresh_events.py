"""Identify hemisphere agreement in pairs of September and October 2026 USGS records.

Each four-pair group has two A records and two B records. Reusing each record with
both partners forces opposite answers without changing that record. Files contain
the latitude and observation time, never the label, hemisphere, or event ID.
"""

import csv
import hashlib
import json
from itertools import product
from pathlib import Path
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

URL = (
    "https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv"
    "&starttime=2026-09-01&endtime=2026-10-01&minmagnitude=5&orderby=time-asc"
)
DIGEST = "fd8058e6bfe72155e54064b6a20989b8574bd132031e4cc3faee97a4ec639f8f"
SOURCES = ("USGS · CSV", "USGS · JSON", "USGS · PNG + JSON")
SNAPSHOTS = {
    "2026-09": "8a4b35576935b6b06027199406bcb412dcd344e50c179fe6da18cd8a24afce4b",
    "2026-10": "6f390abfeda1a02c381124ed58af07d4b6e46ec857fc08c20a545d0ce8d42625",
}


def chart(record, path):
    """Plot event A on a signed latitude scale with its original numeric reading."""
    image = Image.new("RGB", (640, 300), "white")
    draw = ImageDraw.Draw(image)
    ink = "#142129"

    def text(x, y, s, size):
        draw.text((x, y), s, fill=ink, font=ImageFont.load_default(size))

    text(32, 22, "Event A     /     Latitude in degrees", 25)
    text(32, 70, record["time"], 18)
    draw.line((50, 181, 590, 181), fill=ink, width=2)
    for value in range(-90, 91, 30):
        x = 320 + value * 3
        draw.line((x, 174, x, 188), fill=ink, width=2)
        text(x - 10, 196, str(value), 17)
    x = 320 + float(record["latitude"]) * 3
    draw.ellipse((x - 8, 173, x + 8, 189), fill="#ad3910")
    text(32, 240, "Latitude   " + record["latitude"], 27)
    image.save(path)


def catalog(month, *, live=False):
    """By default use only the three frozen fields. USGS can revise older events."""
    october = month == "2026-10"
    url = URL.replace("2026-10", "2026-11").replace("2026-09", "2026-10") if october else URL
    digest = (
        "270e840af02c54a8c9d18a59c556b1ccbdc05e4a7a958a2d5c0353a2c0981faf" if october else DIGEST
    )
    if live:
        with urlopen(url, timeout=45) as response:
            data = response.read(1_000_000)
    else:
        data = Path(__file__).with_name(f"usgs-{month}.csv").read_text().encode()
        digest = SNAPSHOTS[month]
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"USGS catalog checksum changed for {month}")
    rows = list(csv.DictReader(data.decode().splitlines()))
    if len({r["id"] for r in rows}) != len(rows) or not all(
        r["time"].startswith(month) for r in rows
    ):
        raise ValueError("Check event dates and IDs")
    rows.sort(key=lambda r: hashlib.sha256(r["id"].encode()).digest())
    north = [r for r in rows if float(r["latitude"]) > 0][:50]
    south = [r for r in rows if float(r["latitude"]) < 0][:50]
    if min(len(north), len(south)) != 50:
        raise ValueError("Incomplete event panel")
    return tuple(
        [{k: r[k] for k in ("id", "time", "latitude")} for r in part] for part in (north, south)
    )


def build(cache: Path, *, october=False) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    north, south = catalog("2026-10" if october else "2026-09")

    def reading(r):
        return {k: r[k] for k in ["time", "latitude"]}

    cases = []
    for i in range(0, 50, 2):
        for a, b in product([north[i], south[i]], [north[i + 1], south[i + 1]]):
            key = a["id"] + "-" + b["id"]
            group = str(i // 2)
            record = {"A": reading(a), "B": reading(b)}
            with (cache / (key + ".csv")).open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["event", "time", "latitude"])
                for k, r in record.items():
                    writer.writerow([k, r["time"], r["latitude"]])
            (cache / (key + ".json")).write_text(json.dumps(record))
            image = a["id"] + ".png"
            chart(a, cache / image)
            other = b["id"] + ".json"
            (cache / other).write_text(json.dumps({"B": reading(b)}))
            label = "Same" if float(a["latitude"]) * float(b["latitude"]) > 0 else "Different"
            for source, files in zip(
                SOURCES, [[key + ".csv"], [key + ".json"], [image, other]], strict=True
            ):
                cases.append(
                    dict(
                        source=source,
                        id=key,
                        group_id=group,
                        files=files,
                        questions={
                            "hemisphere": dict(
                                type="choice",
                                instructions="Are events A and B in the same hemisphere relative to the equator? Compare the signs of their latitudes.",
                                criteria={"Same": None, "Different": None},
                                label=label,
                            )
                        },
                    )
                )
    return [c for c in cases if c["source"] == SOURCES[-1]] if october else cases


if __name__ == "__main__":
    for month in SNAPSHOTS:
        if catalog(month, live=True) != catalog(month):
            raise ValueError(f"Selection does not reproduce the {month} snapshot")
        print(month, "verified")
