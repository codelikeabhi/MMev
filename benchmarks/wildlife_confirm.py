"""Rebuild the independent wildlife confirmation panel from pinned recordings.

Source: https://api.inaturalist.org/v1/docs/ (GET /observations, 2026-12-19).
For iconic_taxa Insecta, Amphibia, Aves in that order, use the first 160
results in descending ID order, sounds=true, quality_grade=research,
sound_license=cc-by, d1=2026-08-01, d2=2026-12-18. Select 30 sound-only
observations per class observed and created from October 1 onward. Exclude
development and first test observers, repeated observers, repeated source
recordings or waveforms, and first recordings over 12 MiB, under 5 s, or silent.

The pinned manifest holds the observation URL and iNaturalist's attribution
for each first recording (CC BY, https://creativecommons.org/licenses/by/).
The source media URL is https://static.inaturalist.org/sounds/{sound}.
The cache keeps original files and the first five seconds as 16 kHz mono
16-bit PCM with PyAV 19.1.0. No media, coordinates, or model fits are bundled.
Dates are self-reported. Community labels identify the observation as a whole.
Other sounds may dominate the first five seconds.
"""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import wildlife_test
    from .fresh_sounds import RECORDINGS, _clip, _download
else:
    import wildlife_test
    from fresh_sounds import RECORDINGS, _clip, _download

SOURCE = "iNaturalist audio confirmation"
MANIFEST = Path(__file__).with_suffix(".json")
SHA256 = "2279a2d93536c2bf9a2ba57fe4b3b10bb10981be0d0965e5c023481d801aeb07"


def _verify_split(panel):
    raw = wildlife_test.MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != wildlife_test.SHA256:
        raise ValueError("Development or first test manifest changed")
    previous = json.loads(raw)
    wildlife_test._verify_split(previous)
    if panel.keys() != RECORDINGS.keys() or any(len(rows) != 30 for rows in panel.values()):
        raise ValueError("Expected 30 confirmation recordings per class")
    new = [r for rows in panel.values() for r in rows]
    prior = previous["development"] + [r for rows in previous["test"].values() for r in rows]
    for field in ("observation", "observer", "original", "pcm"):
        if len({r[field] for r in prior + new}) != len(prior) + len(new):
            raise ValueError(f"Repeated {field} across wildlife panels")
    for row in new:
        if not "2026-10-01" <= row["observed"] <= "2026-12-18":
            raise ValueError("Observation outside the confirmation period")
        if not "2026-10-01" <= row["created"] <= "2026-12-19":
            raise ValueError("Upload outside the confirmation period")
        if row["license"] != "cc-by" or not row["attribution"].strip():
            raise ValueError("Missing CC BY credit")
        if row["url"] != f"https://www.inaturalist.org/observations/{row['observation']}":
            raise ValueError("Mismatched source link")


def build(cache: Path) -> list[dict]:
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Wildlife confirmation manifest changed")
    panel = json.loads(raw)
    _verify_split(panel)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in RECORDINGS:
        for row in panel[label]:
            filename = row["original"] + ".wav"
            _clip(_download(cache, row["sound"], row["original"]), cache / filename)
            if wildlife_test._wave_hash(cache / filename) != row["pcm"]:
                raise ValueError(f"Decoded waveform changed for observation {row['observation']}")
            rows.append(
                {
                    "source": SOURCE,
                    "id": str(row["observation"]),
                    "group_id": str(row["observation"]),
                    "files": [filename],
                    "questions": {
                        "classify": {
                            "type": "choice",
                            "instructions": "Which animal group is making the main sound in this wildlife recording?",
                            "criteria": dict.fromkeys(RECORDINGS),
                            "label": label,
                        }
                    },
                }
            )
    return rows
