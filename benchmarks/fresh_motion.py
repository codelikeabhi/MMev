"""Build external audio and video panels without exposing file names to the scorer.

Free Spoken Digit Dataset (CC BY-SA 4.0):
https://github.com/Jakobovski/free-spoken-digit-dataset
UCF101 (Soomro, Zamir and Shah), via Sayak Paul's subset:
https://www.crcv.ucf.edu/data/UCF101.php
https://huggingface.co/datasets/sayakpaul/ucf101-subset
The subset card lists Apache 2.0. Source videos may carry separate rights.
Source recordings and derived clips remain in the local cache.
"""

import hashlib
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

FSDD = "26eb9aaf76e81b692f806f9140c2d2777410d7a1"
UCF = "b9984b8d2a95e4a1879e1b071e9433858d0bc24a"
SPEAKERS = ("george", "jackson", "lucas", "nicolas", "theo", "yweweler")


def _archive(path, url, digest):
    path.parent.mkdir(parents=True, exist_ok=True)

    def verify(candidate):
        with candidate.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected archive bytes for {path.name}")

    if path.exists():
        verify(path)
    else:
        with TemporaryDirectory(dir=path.parent) as folder:
            temp = Path(folder) / path.name
            with urlopen(url, timeout=120) as response, temp.open("wb") as f:
                shutil.copyfileobj(response, f)
            verify(temp)
            temp.replace(path)
    return path


def _case(source, filename, prompt, choices, label):
    return {
        "source": source,
        "id": Path(filename).stem,
        "files": [filename],
        "questions": {
            "classify": {
                "type": "choice",
                "instructions": prompt,
                "criteria": dict.fromkeys(choices),
                "label": label,
            }
        },
    }


def audio(cache: Path, *, training=False) -> list[dict]:
    """Use test repetitions 0 and 4, or five disjoint training repetitions."""
    path = _archive(
        cache / "fsdd.zip",
        f"https://codeload.github.com/Jakobovski/free-spoken-digit-dataset/zip/{FSDD}",
        "beaca4fb849cad13103b2cffba913b3d7fdb5f15222da4ddd07187b3c38a757a",
    )
    choices = [str(i) for i in range(10)]
    rows = []
    with ZipFile(path) as z:
        for speaker in SPEAKERS:
            for digit in choices:
                for repeat in range(5, 50, 10) if training else (0, 4):
                    name = f"{digit}_{speaker}_{repeat}.wav"
                    raw = z.read(f"free-spoken-digit-dataset-{FSDD}/recordings/{name}")
                    target = hashlib.sha256(raw).hexdigest() + ".wav"
                    (cache / target).write_bytes(raw)
                    row = _case(
                        "FSDD", target, "Which digit is spoken in the recording?", choices, digit
                    )
                    row["group_id"] = speaker
                    rows.append(row)
    return rows


ACTIONS = {
    "ApplyEyeMakeup": "Applying eye makeup",
    "ApplyLipstick": "Applying lipstick",
    "Archery": "Archery",
    "BabyCrawling": "Baby crawling",
    "BalanceBeam": "Balance beam gymnastics",
    "BandMarching": "Marching band",
    "BaseballPitch": "Pitching a baseball",
    "Basketball": "Playing basketball",
    "BasketballDunk": "Dunking a basketball",
    "BenchPress": "Bench press",
}


def _clip(raw, target):
    """Copy only the first two seconds of picture packets. Discard sound and metadata."""
    import io

    import av

    with av.open(io.BytesIO(raw), format="avi") as video, av.open(str(target), mode="w") as out:
        src = video.streams.video[0]
        dst = out.add_stream_from_template(src)
        limit = int(2 * src.average_rate)
        for i, packet in enumerate(video.demux(src)):
            if i >= limit or packet.dts is None:
                break
            packet.stream = dst
            out.mux(packet)


def video(cache: Path) -> list[dict]:
    """Take four test videos per class, visiting each group before reusing one."""
    path = _archive(
        cache / "ucf101.tar.gz",
        f"https://huggingface.co/datasets/sayakpaul/ucf101-subset/resolve/{UCF}/UCF101_subset.tar.gz",
        "e9fcc76af48d320be88c5265f2e0576ecd615956976f6ce4742fdf2b042b71eb",
    )
    rows = []
    with tarfile.open(path) as video_set:
        names = sorted(video_set.getnames())
        for action, label in ACTIONS.items():
            groups = {}
            candidates = []
            for name in names:
                if name.startswith(f"UCF101_subset/test/{action}/v_") and name.endswith(".avi"):
                    group = name.rsplit("_", 1)[0]
                    candidates.append((groups.get(group, 0), group, name))
                    groups[group] = groups.get(group, 0) + 1
            if len(candidates) < 4:
                raise ValueError(f"Insufficient test clips for {action}")
            for _, group, name in sorted(candidates)[:4]:
                with video_set.extractfile(name) as f:
                    raw = f.read()
                filename = hashlib.sha256(raw).hexdigest() + ".avi"
                _clip(raw, cache / filename)
                row = _case(
                    "UCF101",
                    filename,
                    "Which action is shown in the video? Choose the most specific matching action.",
                    ACTIONS.values(),
                    label,
                )
                row["group_id"] = hashlib.sha256(group.encode()).hexdigest()
                rows.append(row)
    return rows


def build(cache: Path) -> list[dict]:
    return audio(cache) + video(cache)
