"""Additional isolated views of a text decision, with all scores mapped to user order."""

import numpy as np

from .ordering import predict_views
from .packing import LETTERS, options
from .schema import Choice, Noul, Score

WEIGHTS = (2, 1, 1, 1)
# Fitted separately on the Kev development panel for Gemma E2B.
E2B_TEMPERATURE = 3.5
ADVICE = "Check the evidence, conditions and exceptions before choosing. "
VERDICT = "\nIs the proposed answer correct according to the context?"


def alternatives(q):
    if isinstance(q, Noul):
        if not q.criteria:
            return ["No", "Yes"]
        return ["No. " + q.criteria.false_description, "Yes. " + q.criteria.true_description]
    if isinstance(q, Choice):
        # A...D are common mechanical IDs. The score prompt already prints letters.
        letters = LETTERS[: len(q.criteria)]
        letter_ids = list(q.criteria) in (list(letters), list(letters.lower()))
        labels = []
        for key, description in q.criteria.items():
            text = key.replace("_", " ")
            if description:
                text = description if letter_ids else text + ". " + description
            labels.append(text if text.strip() else key)
        return labels
    return list(q.criteria)


def branches(q):
    labels = alternatives(q)
    instruction = ADVICE + q.instructions
    checks = [q.instructions + "\nProposed answer: " + label + VERDICT for label in labels]
    if (
        len(instruction) > 4096
        or any(len(c) > 4096 for c in checks)
        or len(set(labels)) != len(labels)
    ):
        return [q]
    return [
        q,
        Score(type="score", instructions=instruction, criteria=labels),
        Score(type="score", instructions=instruction, criteria=labels[::-1]),
        *(Noul(type="noul", instructions=c) for c in checks),
    ]


def scores(queries, answers):
    """Columns always follow the original option order, including the reversed branch."""
    rows = []
    for q, a in zip(queries, answers, strict=True):
        row = (
            [1 - a.noul, a.noul]
            if isinstance(q, Noul)
            else [a.probabilities[k] for k in options(q)]
        )
        rows.append(np.log(np.maximum(row, 1e-8)))
    return np.stack([rows[0], rows[1], rows[2][::-1], [p[1] - p[0] for p in rows[3:]]])


def review(request, predict, *, temperature=1.0):
    from .model import answer

    if not 0.01 <= temperature <= 100:
        raise ValueError("Invalid review temperature")
    if any(block.type != "text" for block in request.blocks):
        raise ValueError("Text review requires text input only")
    expanded = {}
    groups = {}
    for key, q in request.questions.items():
        group = {}
        for view in branches(q):
            name = str(len(expanded))
            expanded[name] = view
            group[name] = view
        groups[key] = group
    result = predict_views(request.model_copy(update={"questions": expanded}), predict)
    answers = {}
    for key, group in groups.items():
        outcomes = [result.answers[name] for name in group]
        if len(group) == 1:
            answers[key] = outcomes[0]
            continue
        z = scores(group.values(), outcomes)
        logits = np.average(z, axis=0, weights=WEIGHTS) / temperature
        p = np.exp(logits - logits.max())
        answers[key] = answer(request.questions[key], (p / p.sum()).tolist())
    return result.model_copy(update={"answers": answers})


def calibrate_text(request, result, *, temperature):
    """Scale direct text probabilities without a second pass. Recompute ordinal means."""
    from .model import answer

    if any(block.type != "text" for block in request.blocks):
        raise ValueError("Expected a text-only decision")
    if result.answers.keys() != request.questions.keys():
        raise ValueError("Expected one answer per question")
    if not 0.01 <= temperature <= 100:
        raise ValueError("Invalid temperature")
    answers = {}
    for key, q in request.questions.items():
        a = result.answers[key]
        if a.type != q.type or (
            not isinstance(q, Noul) and set(a.probabilities) != set(options(q))
        ):
            raise ValueError("Response does not match the question")
        if q.type == "score" and list(a.legend.values()) != list(q.criteria):
            raise ValueError("Score legend changed")
        values = (
            [1 - a.noul, a.noul]
            if isinstance(q, Noul)
            else [a.probabilities[k] for k in options(q)]
        )
        z = np.log(np.maximum(values, 1e-8)) / temperature
        p = np.exp(z - z.max())
        answers[key] = answer(q, (p / p.sum()).tolist())
    return result.model_copy(update={"answers": answers})


def plan(request, processor, window):
    """Count tokens locally for one text decision. Require a single packed pass within 2× direct cost."""
    from .packing import PackedLimitError, pack

    if len(request.questions) != 1 or any(b.type != "text" for b in request.blocks):
        raise ValueError("Expected one text question for budgeted review")

    def count(req):
        return pack(req, processor, window)[2].total_input_tokens

    direct = count(request)
    qs = branches(next(iter(request.questions.values())))
    if len(qs) == 1:
        return direct, direct
    expanded = request.model_copy(update={"questions": {str(i): q for i, q in enumerate(qs)}})
    try:
        cost = count(expanded)
    except PackedLimitError:
        return direct, direct
    return direct, cost if cost <= 2 * direct else direct


def budgeted_review(model, request, *, temperature):
    """Experimentally review a single text question when it fits within twice the tokens."""
    if model.backend != "gemma" or model.balance_choices:
        raise ValueError("Budgeted review requires packed Gemma with choice balancing off")
    direct, cost = plan(request, model.processor, model.backbone.config.text_config.sliding_window)
    if direct == cost:
        result = calibrate_text(request, model.predict(request), temperature=temperature)
    else:
        result = review(request, model.predict, temperature=temperature)
    if result.usage.total_input_tokens != cost:
        raise RuntimeError("Unexpected input token count")
    return result
