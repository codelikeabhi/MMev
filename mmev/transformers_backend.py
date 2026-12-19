"""Portable, isolated scoring for causal Transformers with a linear vocabulary head."""

from collections import Counter

import numpy as np
import torch
from PIL import Image

from .media import decode
from .packing import MAX_TOKENS, _plain, prompt
from .schema import TokenCount, Usage


def load(source, config, settings):
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForMultimodalLM,
        AutoProcessor,
        AutoTokenizer,
    )

    if config.is_encoder_decoder:
        raise ValueError("An encoder-decoder checkpoint needs a custom scorer")
    multimodal = any(
        getattr(config, k, None) is not None for k in ("vision_config", "audio_config")
    )
    loader = AutoModelForMultimodalLM if multimodal else AutoModelForCausalLM
    preprocessor = AutoProcessor if multimodal else AutoTokenizer
    processor = preprocessor.from_pretrained(source, **settings)
    model = loader.from_pretrained(source, config=config, dtype="auto", **settings)
    return model, processor


def modalities(processor):
    supported = ["text"]
    if not getattr(processor, "chat_template", None):
        return supported
    if hasattr(processor, "image_processor") and processor.image_processor is not None:
        supported.extend(("image", "document", "video"))
    if getattr(processor, "feature_extractor", None) is not None:
        supported.append("audio")
    return supported


def _encode_prompt(processor, parts, question, binary_letters):
    tokenizer = getattr(processor, "tokenizer", processor)
    images = [part for part in parts if isinstance(part, Image.Image)]
    audio = [part for part in parts if isinstance(part, np.ndarray)]
    if audio and "audio" not in modalities(processor):
        raise ValueError("This checkpoint cannot process audio, including a video soundtrack")
    content = [{"type": "text", "text": "Context:\n"}]
    for part in parts:
        if isinstance(part, str):
            if content[-1]["type"] == "text":
                content[-1]["text"] += part
            else:
                content.append({"type": "text", "text": part})
        else:
            content.append({"type": "image" if isinstance(part, Image.Image) else "audio"})
    for block in content:
        if block["type"] == "text":
            block["text"] = _plain(block["text"])
    tail = "\n\nQuestion: " + prompt(question, binary_letters=binary_letters)
    text = "".join(b.get("text", "") for b in content) + tail
    if images or audio:
        if not getattr(processor, "chat_template", None):
            raise ValueError("Multimodal inference requires a processor with a chat template")
        content.append({"type": "text", "text": tail})
        # Render placeholders first. The processor receives only already-decoded media.
        rendered = processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        media = {}
        if images:
            media["images"] = images
        if audio:
            media["audio"] = audio
        return processor(text=rendered, **media, add_special_tokens=False, return_tensors="pt")
    chat = bool(getattr(tokenizer, "chat_template", None))
    if chat:
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    else:
        text += "\nAnswer:"
    return tokenizer(
        text, add_special_tokens=not chat, return_tensors="pt", return_token_type_ids=False
    )


def _counts(inputs, processor, config, parts):
    ids = inputs["input_ids"]
    counts = Counter(text=ids.numel())
    for key, cls in (("image", Image.Image), ("audio", np.ndarray)):
        if not any(isinstance(p, cls) for p in parts):
            continue
        token = getattr(processor, f"{key}_token_id", None)
        if token is None:
            token = getattr(config, f"{key}_token_id", None)
        if token is None:
            token = getattr(config, f"{key}_token_index", None)
        n = int((ids == token).sum()) if token is not None else 0
        fields = (
            {"pixel_values", "image_patches"}
            if key == "image"
            else {"input_features", "input_values", "audio_values"}
        )
        if n < sum(isinstance(p, cls) for p in parts) or not any(
            isinstance(inputs.get(field), torch.Tensor) and inputs[field].numel()
            for field in fields
        ):
            raise ValueError(
                f"Could not verify {key} tokens and features. Use a compatible processor or custom scorer"
            )
        counts[key] += n
        counts["text"] -= n
    return counts


@torch.no_grad()
def encode(engine, request):
    """One independent call per question, including the cost of repeated context."""
    parts = decode(request.blocks)
    counts = Counter()
    features = []
    for q in request.questions.values():
        batch = _encode_prompt(engine.processor, parts, q, engine.head.binary_letters)
        length = batch["input_ids"].shape[-1]
        if length > engine.context_limit:
            raise ValueError(f"Question with context exceeds {engine.context_limit} tokens")
        counts.update(_counts(batch, engine.processor, engine.backbone.config, parts))
        inputs = {
            key: value.to(
                engine.device,
                dtype=engine.backbone.dtype if value.is_floating_point() else value.dtype,
            )
            for key, value in batch.items()
            if isinstance(value, torch.Tensor)
        }
        result = engine.backbone(**inputs, use_cache=False, return_dict=True)
        hidden = getattr(result, "last_hidden_state", None)
        if hidden is None or hidden.ndim != 3 or hidden.size(-1) != engine.head.weight.size(-1):
            raise ValueError("Backbone must expose final hidden states compatible with its LM head")
        features.append(hidden[0, -1].float().cpu())
    total = sum(counts.values())
    return torch.stack(features), Usage(
        total_input_tokens=total,
        total_tokens=total,
        input_tokens_by_modality=[TokenCount(modality=k, tokens=n) for k, n in counts.items() if n],
    )


def context_limit(config, tokenizer):
    text_config = config.get_text_config()
    return min(
        MAX_TOKENS,
        getattr(text_config, "max_position_embeddings", None) or MAX_TOKENS,
        getattr(tokenizer, "model_max_length", None) or MAX_TOKENS,
    )
