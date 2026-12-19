"""Post-selection sensitivity checks on the held-out ESC-10 recordings."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from mmev import GemmaAudioEncoder, Specialist
from mmev.audio import add_white_noise
from mmev.benchmarks import benchmark
from mmev.evaluation import metrics
from mmev.media import decode


def variants(waveform, rng, pink_rng):
    yield "clean", waveform
    yield "gain_minus_12_db", waveform * np.float32(10 ** (-12 / 20))
    yield "white_noise_10_db_snr", add_white_noise(waveform, rng, 10)
    spectrum = np.fft.rfft(pink_rng.standard_normal(waveform.shape))
    spectrum[0] = 0
    spectrum[1:] /= np.sqrt(np.arange(1, len(spectrum)))
    pink = np.fft.irfft(spectrum, n=len(waveform))
    scale = np.linalg.norm(waveform) / np.linalg.norm(pink) / np.sqrt(10)
    yield "pink_noise_10_db_snr", np.clip(waveform + pink * scale, -1, 1).astype(np.float32)


@torch.inference_mode()
def run(model, cache):
    def score(wave):
        return (
            (model.head.logits(model.encoder(wave)).double() / model.temperature).softmax(0).numpy()
        )

    rng = np.random.default_rng(42)
    pink_rng = np.random.default_rng(999)
    pairs = {}
    for ex in benchmark("esc10", cache, esc_fold=5):
        assert ex.request.questions["sound"] == model.question
        wav = decode(ex.request.blocks)[0]
        for name, x in variants(wav, rng, pink_rng):
            pairs.setdefault(name, []).append((score(x), ex.targets["sound"]))
    report = {}
    for name, rows in pairs.items():
        accepted = [p.argmax() == np.argmax(y) for p, y in rows if p.max() >= 0.90]
        report[name] = {
            **metrics(rows),
            "accepted_at_90": len(accepted),
            "accepted_errors": int(len(accepted) - sum(accepted)),
        }
    silent = score(np.zeros(80000, dtype=np.float32))
    report["silence"] = {
        "winner": list(model.question.criteria)[silent.argmax()],
        "confidence": float(silent.max()),
    }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-head", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/mmev"))
    args = parser.parse_args()
    encoder = GemmaAudioEncoder(model_path=args.model_path)
    model = Specialist.load(encoder, args.audio_head)
    print(json.dumps(run(model, args.cache), indent=2))
