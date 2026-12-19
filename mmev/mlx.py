"""Optional text scorer on Apple silicon. No MLX import on other code paths."""

import re
from datetime import date

from .model import MMev
from .packing import LETTERS, _plain, options, prompt
from .schema import Noul

CHECKPOINT = "mlx-community/Qwen3.5-9B-4bit"
REVISION = "8b2b98c00a6b4d291155e4890773ca8f769aee53"
MONTHS = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
DATES = re.compile(
    r"\b(?:(\d{4})-(\d{2})-(\d{2})|(" + "|".join(MONTHS) + r") (\d{1,2}), (\d{4}))\b", re.I
)


def calendar_fact(text):
    """Only add a difference for two explicit, unambiguous calendar dates."""
    dates = []
    for m in DATES.finditer(text):
        if len(dates) == 2:
            return ""
        year, month, day, name, d, y = m.groups()
        try:
            when = (
                date(int(y), MONTHS.index(name.title()) + 1, int(d))
                if name
                else date(int(year), int(month), int(day))
            )
        except ValueError:
            return ""
        dates.append((m[0], when))
    if len(dates) != 2:
        return ""
    (a, first), (b, second) = dates
    n = (second - first).days
    if not n:
        return f"{a} and {b} are the same calendar date."
    unit = "day" if abs(n) == 1 else "days"
    return f"{b} is {abs(n)} calendar {unit} {'after' if n > 0 else 'before'} {a}."


def qwen_text(model_path=None, *, calendar=False):
    """Return an MMev scorer for the pinned Qwen3.5 MLX architecture."""
    import mlx.core as mx
    from mlx_lm import load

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

    def score(parts, question):
        keys = options(question)
        codes = binary if isinstance(question, Noul) else letters[: len(keys)]
        text = _plain("\n".join(parts))
        fact = calendar_fact(text) if calendar else ""
        if fact:
            text += "\n\nCalendar calculation: " + fact
        content = f"Context:\n{text}\n\n{prompt(question)}"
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
        hidden = lm.model(mx.array([ids]))[:, -1:, :]
        logits = lm.lm_head(hidden)[0, 0, mx.array(codes)].astype(mx.float32).tolist()
        return dict(zip(keys, logits, strict=True))

    return MMev.from_scorer(
        CHECKPOINT + ("+calendar" if calendar else ""),
        score,
        revision=REVISION if str(model_path).endswith(REVISION) else "local",
    )
