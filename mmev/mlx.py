"""Optional text scorer on Apple silicon. No MLX import on other code paths."""

import math

from .model import MMev
from .packing import LETTERS, _plain, options, prompt
from .policy import PolicyCompiler, calendar_fact
from .schema import Noul

CHECKPOINT = "mlx-community/Qwen3.5-9B-4bit"
REVISION = "8b2b98c00a6b4d291155e4890773ca8f769aee53"


def qwen_components(model_path=None, *, calendar=False):
    """Load the frozen scorer and a policy translator sharing the same weights."""
    import mlx.core as mx
    from mlx_lm import generate, load

    if model_path is None:
        from huggingface_hub import snapshot_download

        model_path = snapshot_download(CHECKPOINT, revision=REVISION)
    model, tok = load(str(model_path))
    lm = model.language_model

    def token(word):
        ids = tok.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError("Expected single-token readout options")
        return ids[0]

    binary = [token("No"), token("Yes")]
    letters = [token(c) for c in LETTERS]

    def encode(content):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if len(ids) > 6144:
            raise ValueError("Input exceeds 6144 tokens")
        return ids

    def translate(instruction):
        return generate(model, tok, prompt=encode(_plain(instruction)), max_tokens=128)

    def score(parts, question):
        keys = options(question)
        codes = binary if isinstance(question, Noul) else letters[: len(keys)]
        text = _plain("\n".join(parts))
        fact = calendar_fact(text) if calendar else ""
        if fact:
            text += "\n\nCalendar calculation: " + fact
        content = f"Context:\n{text}\n\n{prompt(question)}"
        ids = encode(content)
        hidden = lm.model(mx.array([ids]))[:, -1:, :]
        logits = lm.lm_head(hidden)[0, 0, mx.array(codes)].astype(mx.float32).tolist()
        return dict(zip(keys, logits, strict=True))

    base = MMev.from_scorer(
        CHECKPOINT + ("+calendar" if calendar else ""),
        score,
        revision=REVISION if str(model_path).endswith(REVISION) else "local",
    )

    return base, PolicyCompiler(translate)


def qwen_text(model_path=None, *, calendar=False, policy_confidence=None, temperature=1.0):
    """Temperature scales direct scores. Supply a separate confidence to enable policies."""
    if policy_confidence is not None and not 0.5 < policy_confidence < 1:
        raise ValueError("Expected a policy confidence between 0.5 and 1")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Expected a finite, positive temperature")
    base, compiler = qwen_components(model_path, calendar=calendar)
    if policy_confidence is None and temperature == 1:
        return base

    def score(parts, question):
        if policy_confidence is not None:
            result = compiler.score(parts, question, policy_confidence)
            if result is not None:
                return result
        return {k: v / temperature for k, v in base.scorer(parts, question).items()}

    suffix = "+policy" if policy_confidence is not None else ""
    if temperature != 1:
        suffix += "+temperature"
    return MMev.from_scorer(base.model_id + suffix, score, revision=base.revision)
