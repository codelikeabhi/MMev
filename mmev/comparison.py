"""Ask the same questions about each file independently and compare matching options."""

from math import fsum, prod

from pydantic import BaseModel

from .schema import DecisionRequest, NoulAnswer, Result


class Agreement(BaseModel):
    winners: list[str]
    unanimous: bool
    overlap: float


class FileComparison(BaseModel):
    results: list[Result]
    agreement: dict[str, Agreement]


def _probabilities(answer):
    if isinstance(answer, NoulAnswer):
        return {"false": 1 - answer.noul, "true": answer.noul}
    return answer.probabilities


def compare_files(model, request: DecisionRequest) -> FileComparison:
    """Run once per input block. Overlap is the chance independent draws all match."""
    if len(request.blocks) < 2:
        raise ValueError("Compare at least two input blocks")
    results = [model.predict(request.model_copy(update={"input": [b]})) for b in request.blocks]
    agreement = {}
    for key in request.questions:
        views = [_probabilities(r.answers[key]) for r in results]
        winners = [max(p, key=p.get) for p in views]
        overlap = fsum(prod(p[option] for p in views) for option in views[0])
        agreement[key] = Agreement(
            winners=winners, unanimous=len(set(winners)) == 1, overlap=overlap
        )
    return FileComparison(results=results, agreement=agreement)
