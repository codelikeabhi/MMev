"""Public request and response types, independent of the model runtime."""

import json
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

MAX_OPTIONS = 26
MAX_BYTES = 16 * 1024 * 1024
NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
QuestionKey = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_-]{1,64}$")]
ModelId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Text(StrictModel):
    type: Literal["text"] = "text"
    text: str = Field(min_length=1, max_length=100_000)


class Media(StrictModel):
    type: Literal["image", "audio", "video", "document"]
    mime_type: str
    data: str = Field(min_length=1, max_length=4 * ((MAX_BYTES + 2) // 3))


Block = Annotated[Text | Media, Field(discriminator="type")]


class YesNoCriteria(StrictModel):
    true_description: NonEmpty
    false_description: NonEmpty


class Question(StrictModel):
    instructions: NonEmpty = Field(max_length=4096)


class Noul(Question):
    type: Literal["noul"] = "noul"
    criteria: YesNoCriteria | None = None


class Choice(Question):
    type: Literal["choice"] = "choice"
    criteria: dict[str, str | None] = Field(min_length=2, max_length=MAX_OPTIONS)

    @model_validator(mode="after")
    def validate_keys(self) -> Self:
        for key in self.criteria:
            if not 1 <= len(key) <= 128 or key.strip() != key or not key.isprintable():
                raise ValueError("Use printable choice keys with no surrounding whitespace")
        self.criteria = dict(sorted(self.criteria.items()))
        return self


class Score(Question):
    type: Literal["score"] = "score"
    criteria: list[NonEmpty] = Field(min_length=2, max_length=MAX_OPTIONS)


Query = Annotated[Noul | Choice | Score, Field(discriminator="type")]


class DecisionRequest(StrictModel):
    model: ModelId = "mmev"
    input: str | Block | Annotated[list[Block], Field(min_length=1, max_length=32)]
    questions: dict[QuestionKey, Query] = Field(min_length=1, max_length=64)

    @model_validator(mode="before")
    @classmethod
    def accept_state(cls, value):
        if isinstance(value, dict) and "state" in value and "input" not in value:
            value = value.copy()
            state = value.pop("state")
            if isinstance(state, (dict, list)):
                state = json.dumps(state, ensure_ascii=False, allow_nan=False)
            value["input"] = state
        return value

    @property
    def blocks(self) -> list[Block]:
        if isinstance(self.input, str):
            return [Text(type="text", text=self.input)]
        return self.input if isinstance(self.input, list) else [self.input]

    @model_validator(mode="after")
    def check_size(self) -> Self:
        if not any(isinstance(b, Media) or b.text.strip() for b in self.blocks):
            raise ValueError("Input cannot be blank")
        if sum(len(b.data) for b in self.blocks if isinstance(b, Media)) > 4 * (
            MAX_BYTES // 3 + 32
        ):
            raise ValueError("Combined media exceeds 16 MiB")
        return self


class PDFCalculation(StrictModel):
    method: Literal["native_pdf_percentage"] = "native_pdf_percentage"
    field: str
    value: str
    operator: Literal[">", "<", "==", ">=", "<="]
    threshold: str
    page: int = Field(ge=1)
    line: int = Field(ge=1)
    model_noul: float = Field(ge=0, le=1)


class NoulAnswer(StrictModel):
    type: Literal["noul"] = "noul"
    noul: float
    confidence: float
    calculation: PDFCalculation | None = Field(default=None, exclude_if=lambda v: v is None)


class ChoiceAnswer(StrictModel):
    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float


class ScoreAnswer(StrictModel):
    type: Literal["score"] = "score"
    score: float
    probabilities: dict[str, float]
    legend: dict[str, str]
    confidence: float


Answer = Annotated[NoulAnswer | ChoiceAnswer | ScoreAnswer, Field(discriminator="type")]


class TokenCount(StrictModel):
    modality: Literal["text", "image", "audio"]
    tokens: int


class Usage(StrictModel):
    total_input_tokens: int
    input_tokens_by_modality: list[TokenCount]
    total_output_tokens: Literal[0] = 0
    total_tokens: int


class Result(StrictModel):
    model: ModelId = "mmev"
    answers: dict[str, Answer]
    usage: Usage | None
