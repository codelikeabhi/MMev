"""Rebuild the 150-recording iNaturalist holdout without fitting or scoring a model.

Collected 2026-12-19 via https://api.inaturalist.org/v1/docs/ (GET /observations).
Query sounds=true, quality_grade=research, sound_license=cc-by, d1=2026-05-01,
d2=2026-09-30, order_by=id, order=desc, per_page=200. Fetch two pages each
for iconic_taxa Insecta and Amphibia and four for Aves. In this taxon order,
take the first 50 eligible observations per taxon by descending ID. Require
sound only, a credited CC BY first recording at most 12 MiB, and five full
seconds of decoded audio with at least one nonzero sample. Exclude observers,
observations, recordings and waveforms shared with any previous panel or
earlier selection. The manifest freezes the sample as the API results evolve.

Each entry links to its observation with the recording credit supplied by
iNaturalist (https://creativecommons.org/licenses/by/). Append 'sound' to
https://static.inaturalist.org/sounds/ to get the original file. Dates are
self-reported. A community label describes the entire observation and a
different sound can dominate the first five seconds.

Use PyAV 19.1.0 to reproduce the five-second 16 kHz mono 16-bit WAV files.
SHA-256 covers the original file, decoded little-endian PCM without its WAV
header and the decimal observer ID separately. No audio is redistributed.
"""

import hashlib
import json
from pathlib import Path

if __package__:
    from . import wildlife_confirm, wildlife_test
    from .fresh_sounds import RECORDINGS, _clip, _download
else:
    import wildlife_confirm
    import wildlife_test
    from fresh_sounds import RECORDINGS, _clip, _download

SOURCE = "iNaturalist audio holdout"
MANIFEST = Path(__file__).with_suffix(".json")
SHA256 = "52fb11b8e5abb69f35b93d2a513bf34a309de8e9aefe6d20b39e2829ef199c49"


def _locked(module):
    raw = module.MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != module.SHA256:
        raise ValueError(f"Changed manifest: {module.MANIFEST.name}")
    return json.loads(raw)


def _verify_split(panel):
    previous = _locked(wildlife_test)
    confirmation = _locked(wildlife_confirm)
    wildlife_confirm._verify_split(confirmation)
    if panel.keys() != RECORDINGS.keys() or any(len(rows) != 50 for rows in panel.values()):
        raise ValueError("Expected 50 holdout recordings per class")
    selected = [r for rows in panel.values() for r in rows]
    recordings = [
        r
        for group in (previous["test"], confirmation, panel)
        for rows in group.values()
        for r in rows
    ]
    all_rows = previous["development"] + recordings
    for field in ("observation", "observer", "original", "pcm"):
        if len({r[field] for r in all_rows}) != len(all_rows):
            raise ValueError(f"Repeated {field} across wildlife panels")
    sounds = [sound for group in RECORDINGS.values() for _, _, sound, _ in group]
    sounds.extend(r["sound"] for r in recordings)
    if len({sound.split(".")[0] for sound in sounds}) != len(all_rows):
        raise ValueError("Repeated sound ID across wildlife panels")
    for row in selected:
        if not "2026-05-01" <= row["observed"] <= "2026-09-30":
            raise ValueError("Observation outside the holdout period")
        if not "2026-05-01" <= row["created"] <= "2026-12-19":
            raise ValueError("Upload outside the holdout period")
        if row["license"] != "cc-by" or not row["attribution"].strip():
            raise ValueError("Missing CC BY credit")
        if row["url"] != f"https://www.inaturalist.org/observations/{row['observation']}":
            raise ValueError("Mismatched source link")


def build(cache: Path) -> list[dict]:
    raw = MANIFEST.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Wildlife holdout manifest changed")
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
