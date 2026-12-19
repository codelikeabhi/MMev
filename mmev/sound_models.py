"""Optional frozen ONNX sound encoders for a single-clip audio specialist."""

import hashlib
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


def signature(name):
    return hashlib.sha256(f"mmev-{name}-mono16k-v1/{MODELS[name][-1]}".encode()).hexdigest()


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
    """Use pinned YAMNet or Perch embeddings. No language decoder or class map."""

    kind = "audio"
    device = "cpu"

    def __init__(self, name, *, model_path=None, offline=False):
        if name not in MODELS:
            raise ValueError("Expected perch or yamnet")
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
        self.signature = signature(name)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

    def __call__(self, waveform):
        if self.name == "perch":
            windows = (len(waveform) + 79999) // 80000
            starts = np.linspace(0, max(len(waveform) - 80000, 0), windows, dtype=int)
            embeddings = []
            for start in starts:
                audio = perch_input(waveform[start : start + 80000])
                output = self.session.run(["embedding"], {"inputs": audio})[0]
                embeddings.append(output[0])
            return torch.from_numpy(np.mean(embeddings, axis=0))
        frames = self.session.run(["output_1"], {"waveform": waveform})[0]
        return torch.from_numpy(np.concatenate((frames.mean(0), frames.std(0))))
