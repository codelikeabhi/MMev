"""Run a frozen prefix of Gemma 4's audio tower without the language model."""

import hashlib
import json

import numpy as np
import torch
from torch import nn

from .media import SAMPLE_RATE
from .model import resolve_model


def add_white_noise(waveform, rng, snr_db):
    """Mix Gaussian noise at a target pre-clipping SNR. Silence stays silent."""
    noise = rng.standard_normal(waveform.shape, dtype=np.float32)
    scale = np.linalg.norm(waveform) / max(np.linalg.norm(noise), 1e-12)
    return np.clip(waveform + noise * (scale / 10 ** (snr_db / 20)), -1, 1).astype(np.float32)


def noise_augmentation(seed=2026):
    rng = np.random.default_rng(seed)
    return lambda waveform: add_white_noise(waveform, rng, rng.uniform(5, 25))


def statistics(frames, mask):
    valid = frames[0, mask[0].bool()].float()
    if valid.numel() == 0:
        raise ValueError("No valid audio frames")
    return torch.cat((valid.mean(0), valid.std(0, unbiased=False)))


class GemmaAudioEncoder:
    """One embedding per clip. Neither a tokenizer nor a decoder runs here."""

    kind = "audio"

    def __init__(
        self, model=None, *, model_path=None, revision=None, offline=False, device="auto", layers=3
    ):
        from transformers import Gemma4AudioFeatureExtractor, Gemma4AudioModel

        source, settings, config, self.model_id, self.revision, self.device = resolve_model(
            model, model_path, revision, offline, device
        )
        cfg = getattr(config, "audio_config", None)
        if cfg and layers is None:
            layers = cfg.num_hidden_layers
        if (
            config.model_type != "gemma4"
            or not cfg
            or type(layers) is not int
            or not 1 <= layers <= cfg.num_hidden_layers
        ):
            raise ValueError("Choose a Gemma 4 audio checkpoint and a valid layer count")
        self.layers = layers
        cfg.num_hidden_layers = layers
        self.processor = Gemma4AudioFeatureExtractor.from_pretrained(source, **settings)
        if self.processor.sampling_rate != SAMPLE_RATE:
            raise ValueError("Expected a 16 kHz feature extractor")

        class Prefix(Gemma4AudioModel):
            # This is a partial load of a composite checkpoint. Ignore only unused
            # weights. Always fail on missing parameters in the retained prefix.
            _keys_to_ignore_on_load_unexpected = [r".*"]

        tower, info = Prefix.from_pretrained(
            source,
            config=cfg,
            attn_implementation="eager",
            dtype=torch.bfloat16,
            output_loading_info=True,
            **settings,
        )
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError("Incomplete audio checkpoint")
        tower.output_proj = nn.Identity()
        # A local copy and a Hub checkout with identical weights must interoperate.
        digest = hashlib.sha256(b"mmev-gemma4-audio-mean-std-v1")
        architecture = {
            k: v
            for k, v in cfg.to_dict().items()
            if not k.startswith("_") and k not in ("transformers_version", "dtype")
        }
        digest.update(json.dumps(architecture, sort_keys=True).encode())
        digest.update(self.processor.to_json_string().encode())
        for key, value in sorted(tower.state_dict().items()):
            digest.update(key.encode())
            digest.update(value.contiguous().view(-1).view(torch.uint8).numpy())
        self.signature = digest.hexdigest()
        self.tower = tower.eval().requires_grad_(False).to(self.device)
        self.parameters = sum(p.numel() for p in self.tower.parameters())

    @torch.inference_mode()
    def encode(self, waveform, *, probe=False):
        batch = self.processor(
            [waveform], sampling_rate=SAMPLE_RATE, return_tensors="pt", truncation=False
        )
        outputs = self.tower(
            batch.input_features.to(self.device, self.tower.dtype),
            attention_mask=batch.input_features_mask.to(self.device),
            output_hidden_states=probe,
        )
        valid = outputs.attention_mask.cpu()
        if probe:
            return torch.stack([statistics(x.cpu(), valid) for x in outputs.hidden_states[1:]])
        return statistics(outputs.last_hidden_state.cpu(), valid)

    def __call__(self, waveform):
        return self.encode(waveform)
