"""Balance letter positions by rotating choice options inside isolated question branches."""

from collections import Counter
from math import fsum

from .packing import PackedLimitError
from .schema import Choice, ChoiceAnswer, DecisionRequest, Result, TokenCount, Usage


def rotations(q: Choice):
    keys = list(q.criteria)
    for offset in range(len(keys)):
        # Public Choice validation canonicalizes key order. Vary presentation only
        # after validation, keeping each key and its full description together.
        order = keys[offset:] + keys[:offset]
        yield q.model_copy(update={"criteria": {k: q.criteria[k] for k in order}})


def average(q: Choice, views: list[ChoiceAnswer]) -> ChoiceAnswer:
    probabilities = {
        k: fsum(view.probabilities[k] for view in views) / len(views) for k in q.criteria
    }
    best = max(probabilities, key=probabilities.get)
    return ChoiceAnswer(choice=best, confidence=probabilities[best], probabilities=probabilities)


def predict_views(request: DecisionRequest, predict) -> Result:
    """Split only overflowing batches and account for each repeated context."""
    questions = list(request.questions.items())
    if len(questions) <= 64:
        try:
            return predict(request)
        except PackedLimitError:
            if len(questions) == 1:
                raise
    middle = len(questions) // 2
    left, right = (
        predict_views(request.model_copy(update={"questions": dict(group)}), predict)
        for group in (questions[:middle], questions[middle:])
    )
    usage = None
    if left.usage and right.usage:
        counts = Counter()
        for item in (left, right):
            for c in item.usage.input_tokens_by_modality:
                counts[c.modality] += c.tokens
        total = sum(counts.values())
        usage = Usage(
            total_input_tokens=total,
            total_tokens=total,
            input_tokens_by_modality=[TokenCount(modality=k, tokens=n) for k, n in counts.items()],
        )
    return Result(model=left.model, answers={**left.answers, **right.answers}, usage=usage)


def balance(request: DecisionRequest, predict) -> Result:
    expanded, groups = {}, {}
    for name, question in request.questions.items():
        views = rotations(question) if isinstance(question, Choice) else [question]
        keys = []
        for view in views:
            key = str(len(expanded))
            keys.append(key)
            expanded[key] = view
        groups[name] = keys
    result = predict_views(request.model_copy(update={"questions": expanded}), predict)
    answers = {}
    for name, q in request.questions.items():
        views = [result.answers[k] for k in groups[name]]
        answers[name] = average(q, views) if isinstance(q, Choice) else views[0]
    return result.model_copy(update={"answers": answers})
