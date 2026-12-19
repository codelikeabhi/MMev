"""Rebuild an observer-disjoint iNaturalist wildlife sound test panel.

Frozen 2026-12-19 from https://api.inaturalist.org/v1/docs/ (GET /observations).
Look up each observation at https://www.inaturalist.org/observations/{observation}.
The first sound of every selected observation was CC0 at collection
(https://creativecommons.org/publicdomain/zero/1.0/). No audio is distributed.

Query sounds=true, quality_grade=research, sound_license=cc0, order_by=id,
order=asc, per_page=160, d1=2026-08-01, d2=2026-12-18 for iconic_taxa Insecta,
Amphibia and Aves in that order. Fill the insect shortfall from 2026-07-11 to
2026-07-31 in descending ID order. Take the first 30 sound-only observations
per class meeting the date and disjointness checks with a CC0 first sound at
most 12 MiB and five full seconds of non-silent audio after clipping. The
recording can include other animal calls. Observation dates are self-reported.

The manifest includes development exclusions. 'observer' is SHA-256 of the
decimal iNaturalist user ID. 'original' hashes the source recording and 'pcm'
hashes its first five seconds of 16 kHz mono little-endian signed 16-bit samples
without the WAV header. Use PyAV 19.1.0 to reproduce the decoded bytes.
"""

import hashlib
import json
import wave
from pathlib import Path

if __package__:
    from .fresh_sounds import RECORDINGS, _clip, _download
else:
    from fresh_sounds import RECORDINGS, _clip, _download

SOURCE = "iNaturalist audio test"
MANIFEST = Path(__file__).with_suffix(".json")
SHA256 = "c6b4064bd53bc7e2a550ec26cbf7b8b385abfb47dc1710b6f882cbba5f4c9521"


def _verify_split(data):
    previous = data["development"]
    test = data["test"]
    expected = {(obs, digest) for cases in RECORDINGS.values() for obs, _, _, digest in cases}
    if len(previous) != 42 or {(r["observation"], r["original"]) for r in previous} != expected:
        raise ValueError("Development panel changed")
    if test.keys() != RECORDINGS.keys() or any(len(rows) != 30 for rows in test.values()):
        raise ValueError("Expected 30 test recordings per class")
    selected = [row for rows in test.values() for row in rows]
    for field in ("observation", "observer", "original", "pcm"):
        if len({row[field] for row in previous + selected}) != len(previous) + len(selected):
            raise ValueError(f"Repeated {field} in development or test")
    for row in selected:
        if not all("2026-07-10" < row[key] <= "2026-12-19" for key in ("observed", "created")):
            raise ValueError("Observation or upload outside the test period")


def _wave_hash(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Unexpected audio format")
        samples = wav.readframes(wav.getnframes())
    if len(samples) != 160000 or not any(samples):
        raise ValueError("Expected five seconds of non-silent audio")
    return hashlib.sha256(samples).hexdigest()


def build(cache: Path) -> list[dict]:
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Wildlife test manifest changed")
    data = json.loads(raw)
    _verify_split(data)
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    for label in RECORDINGS:
        for row in data["test"][label]:
            filename = row["original"] + ".wav"
            _clip(_download(cache, row["sound"], row["original"]), cache / filename)
            if _wave_hash(cache / filename) != row["pcm"]:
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
