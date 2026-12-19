"""A single causal state followed by parallel, position-aligned question branches."""

import string

import numpy as np
import torch
from PIL import Image

from .media import decode
from .schema import Choice, DecisionRequest, Noul, Query, TokenCount, Usage

LETTERS = string.ascii_uppercase
MAX_TOKENS = 6144


class PackedLimitError(ValueError):
    """A packed request may fit if split across fewer branches."""


def options(q: Query) -> list[str]:
    if isinstance(q, Noul):
        return ["false", "true"]
    if isinstance(q, Choice):
        return list(q.criteria)
    return [str(i) for i in range(len(q.criteria))]


def _plain(text: str) -> str:
    # Escape literal control markers, including multimodal placeholders in transcripts.
    return (
        text.replace("<|", "< |")
        .replace("|>", "| >")
        .replace("<bos>", "< bos>")
        .replace("<eos>", "< eos>")
    )


def prompt(q: Query, *, binary_letters=False) -> str:
    lines = [q.instructions]
    if isinstance(q, Noul):
        if binary_letters:
            no = q.criteria.false_description if q.criteria else "No"
            yes = q.criteria.true_description if q.criteria else "Yes"
            lines += [f"A. {no}", f"B. {yes}", "Answer with only the letter A or B."]
        elif q.criteria:
            lines += [f"Yes: {q.criteria.true_description}", f"No: {q.criteria.false_description}"]
        if not binary_letters:
            lines.append("Answer with only Yes or No.")
    else:
        if isinstance(q, Choice):
            labels = [f"{k}: {v}" if v else k for k, v in q.criteria.items()]
        else:
            labels = q.criteria
        lines += [f"{letter}. {label}" for letter, label in zip(LETTERS, labels, strict=False)]
        lines.append("Answer with only the letter of the best option.")
    return _plain("\n".join(lines))


def layout(prefix: int, lengths: list[int], window: int):
    """Return logical positions, SDPA boolean masks and readout indices."""
    if prefix + sum(lengths) > MAX_TOKENS:
        raise PackedLimitError(f"Request exceeds {MAX_TOKENS} packed tokens")
    sizes = [prefix, *lengths]
    branch = torch.repeat_interleave(torch.arange(len(sizes)), torch.tensor(sizes))
    pos = torch.cat([torch.arange(prefix)] + [torch.arange(prefix, prefix + n) for n in lengths])
    same = branch[:, None] == branch[None, :]
    allowed = (same | (branch[None, :] == 0)) & (pos[:, None] >= pos[None, :])
    local = allowed & (pos[:, None] < pos[None, :] + window)
    masks = {"full_attention": allowed[None, None], "sliding_attention": local[None, None]}
    return pos[None], masks, torch.tensor(sizes).cumsum(0)[1:] - 1


def pack(request: DecisionRequest, processor, window: int):
    parts = decode(request.blocks)
    images = [p for p in parts if isinstance(p, Image.Image)]
    audio = [p for p in parts if isinstance(p, np.ndarray)]
    content = []
    text = []
    for part in parts:
        if isinstance(part, str):
            text.append(part)
            continue
        content.append(_plain("".join(text)))
        text.clear()
        content.append(
            processor.image_token if isinstance(part, Image.Image) else processor.audio_token
        )
    content.append(_plain("".join(text)))
    state = "".join(content)
    # Render the chat template once. Each branch closes the same user turn independently.
    template = processor.apply_chat_template(
        [{"role": "user", "content": "STATE"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = template.split("STATE")
    batch = processor(
        text=before + "Context:\n" + state,
        images=images or None,
        audio=audio or None,
        add_special_tokens=False,
        return_tensors="pt",
        images_kwargs={"max_soft_tokens": 140},
    )
    branches = [
        processor.tokenizer.encode("\n\nQuestion: " + prompt(q) + after, add_special_tokens=False)
        for q in request.questions.values()
    ]
    prefix = batch["input_ids"][0]
    pos, masks, ends = layout(prefix.numel(), list(map(len, branches)), window)
    ids = torch.cat([prefix, *(torch.tensor(b) for b in branches)])
    batch["input_ids"] = ids[None]
    batch["attention_mask"] = masks
    batch["position_ids"] = pos
    batch.pop("mm_token_type_ids", None)  # E2B identifies media slots from input_ids.
    counts = {
        "image": int((ids == processor.image_token_id).sum()),
        "audio": int((ids == processor.audio_token_id).sum()),
    }
    counts["text"] = ids.numel() - sum(counts.values())
    usage = Usage(
        total_input_tokens=ids.numel(),
        total_tokens=ids.numel(),
        input_tokens_by_modality=[TokenCount(modality=k, tokens=n) for k, n in counts.items() if n],
    )
    return batch, ends, usage
