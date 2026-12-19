"""Optional frozen ONNX sound encoders for a single-clip audio specialist."""

import hashlib
import json
from pathlib import Path

import av
import numpy as np
import torch

MODELS = {
    "perch": (
        "Calotriton/perch-v2-onnx",
        "bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480",
        "perch_v2.onnx",
        "bf0c8467a924cb074663970ca4a0ab1e143602121930209657d0dff5d5cefa1f",
    ),
    "yamnet": (
        "mydubber-org/yamnet-onnx",
        "fc1697c7001385c7aead5a7411cf0474a4812a5d",
        "yamnet.onnx",
        "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd",
    ),
}


def signature(name, groups=None):
    key = f"mmev-{name}-mono16k-v1/{MODELS[name][-1]}"
    if groups is not None:
        key += f"/relative-top3-v1/{groups}"
    return hashlib.sha256(key.encode()).hexdigest()


def label_groups(groups):
    """Canonicalize disjoint groups of zero-based Perch output indices."""
    if not isinstance(groups, dict) or len(groups) < 2:
        raise ValueError("Expected at least two named Perch label groups")
    seen = set()
    for name, indices in groups.items():
        if (
            not isinstance(name, str)
            or not name.strip()
            or not isinstance(indices, list)
            or len(indices) < 3
        ):
            raise ValueError("Each named group needs at least three Perch labels")
        for i in indices:
            if type(i) is not int or not 0 <= i < 14795 or i in seen:
                raise ValueError("Perch indices must be unique integers from 0 to 14794")
            seen.add(i)
    return {key: sorted(groups[key]) for key in sorted(groups)}


def group_features(logits, indices):
    """Keep three strongest species scores per group, relative to the mean peak."""
    if logits.shape != (14795,) or not np.isfinite(logits).all():
        raise ValueError("Invalid Perch label logits")
    top = np.stack([np.sort(logits[group])[-3:][::-1] for group in indices])
    return (top - top[:, 0].mean()).reshape(-1)


def perch_input(waveform):
    """Upsample the same decoded samples as Gemma. One five-second window."""
    if len(waveform) > 80000:
        raise ValueError("Perch decisions accept at most five seconds")
    frame = av.AudioFrame.from_ndarray(
        np.ascontiguousarray(waveform[None, :], dtype=np.float32), format="fltp", layout="mono"
    )
    frame.sample_rate = 16000
    converter = av.AudioResampler(format="fltp", layout="mono", rate=32000)
    frames = converter.resample(frame) + converter.resample(None)
    x = np.concatenate([v.to_ndarray()[0] for v in frames])
    x -= x.mean()
    x *= 0.25 / max(1e-8, float(np.abs(x).max()))
    return np.pad(x, (0, 160000 - len(x)))[None, :]


class SoundEncoder:
    """Use frozen audio embeddings or relative Perch scores for named groups."""

    kind = "audio"
    device = "cpu"

    def __init__(self, name, *, model_path=None, offline=False, groups=None):
        if name not in MODELS:
            raise ValueError("Expected perch or yamnet")
        self.perch_groups = None
        if groups is not None:
            if name != "perch":
                raise ValueError("Label groups require Perch")
            mapping = label_groups(groups)
            self.perch_groups = json.dumps(mapping, separators=(",", ":"))
            self.indices = [np.array(ids) for ids in mapping.values()]
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ValueError("Install the audio extra to run ONNX audio heads") from exc
        model, revision, filename, digest = MODELS[name]
        if model_path is None:
            from huggingface_hub import hf_hub_download

            path = Path(
                hf_hub_download(model, filename, revision=revision, local_files_only=offline)
            )
        else:
            path = Path(model_path) / filename
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected {name} weights")
        self.name = name
        self.signature = signature(name, self.perch_groups)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, waveform):
        if self.name == "perch":
            windows = (len(waveform) + 79999) // 80000
            starts = np.linspace(0, max(len(waveform) - 80000, 0), windows, dtype=int)
            embeddings = []
            indices = getattr(self, "indices", None)
            for start in starts:
                audio = perch_input(waveform[start : start + 80000])
                key = "label" if indices is not None else "embedding"
                output = self.session.run([key], {"inputs": audio})[0][0]
                embeddings.append(
                    group_features(output, indices) if indices is not None else output
                )
            return torch.from_numpy(np.mean(embeddings, axis=0))
        frames = self.session.run(["output_1"], {"waveform": waveform})[0]
        return torch.from_numpy(np.concatenate((frames.mean(0), frames.std(0))))
