"""Frozen Gemma 4 encoder and a small, trainable decision head."""

from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .packing import LETTERS, options, pack
from .schema import (
    Choice,
    ChoiceAnswer,
    DecisionRequest,
    Noul,
    NoulAnswer,
    Query,
    Result,
    ScoreAnswer,
)

CHECKPOINT = "google/gemma-4-E2B-it"
REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"


def answer(q: Query, probabilities: list[float]):
    confidence = max(probabilities)
    if isinstance(q, Noul):
        return NoulAnswer(noul=probabilities[1], confidence=confidence)
    probs = dict(zip(options(q), probabilities, strict=True))
    if isinstance(q, Choice):
        return ChoiceAnswer(
            choice=max(probs, key=probs.get), probabilities=probs, confidence=confidence
        )
    return ScoreAnswer(
        score=sum(i * p for i, p in enumerate(probabilities)),
        probabilities=probs,
        legend=dict(zip(probs, q.criteria, strict=True)),
        confidence=confidence,
    )


class DecisionHead(nn.Module):
    """Two binary rows and 26 choice/rubric rows initialized from tied token embeddings."""

    def __init__(self, embeddings, tokenizer, softcap: float):
        super().__init__()
        codes = ["No", "Yes", *LETTERS]
        ids = [tokenizer.encode(c, add_special_tokens=False) for c in codes]
        if any(len(i) != 1 for i in ids) or len({i[0] for i in ids}) != len(codes):
            raise ValueError("The backbone must encode each decision code as one distinct token")
        self.weight = nn.Parameter(embeddings.detach()[[i[0] for i in ids]].float().cpu())
        self.softcap = softcap
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(self, features, questions: list[Query]):
        raw = nn.functional.linear(features, self.weight)
        if self.softcap:
            raw = self.softcap * torch.tanh(raw / self.softcap)
        rows = []
        for row, q in zip(raw, questions, strict=True):
            rows.append(row[:2] if isinstance(q, Noul) else row[2 : 2 + len(q.criteria)])
        return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-torch.inf)

    def save(self, path: str | Path):
        save_file(
            self.state_dict(), str(path), metadata={"backbone": CHECKPOINT, "revision": REVISION}
        )

    def load(self, path: str | Path):
        self.load_state_dict(load_file(str(path)))
        if (
            not self.temperature.isfinite()
            or self.temperature <= 0
            or not self.weight.isfinite().all()
        ):
            raise ValueError("Invalid decision head")


class MMev:
    def __init__(self, *, device="auto", model_path=None, head=None):
        from transformers import AutoProcessor, Gemma4Model

        if device == "auto":
            device = (
                "cuda"
                if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        source = str(model_path or CHECKPOINT)
        kwargs = {"local_files_only": True} if model_path else {"revision": REVISION}
        processor = AutoProcessor.from_pretrained(source, **kwargs)
        model = Gemma4Model.from_pretrained(
            source,
            dtype=torch.bfloat16,
            attn_implementation={
                "text_config": "sdpa",
                "vision_config": "sdpa",
                "audio_config": "eager",
            },
            **kwargs,
        ).to(device)
        self._setup(model, processor)
        if head:
            self.head.load(head)

    def _setup(self, model, processor):
        self.backbone = model.eval().requires_grad_(False)
        self.processor = processor
        config = model.config.text_config
        if config.use_bidirectional_attention or not config.tie_word_embeddings:
            raise ValueError("Expected a causal Gemma 4 backbone with tied embeddings")
        self.head = DecisionHead(
            model.get_input_embeddings().weight, processor.tokenizer, config.final_logit_softcapping
        )

    @torch.no_grad()
    def encode(self, request: DecisionRequest):
        batch, ends, usage = pack(
            request, self.processor, self.backbone.config.text_config.sliding_window
        )
        device, dtype = self.backbone.device, self.backbone.dtype
        inputs = {}
        for key, value in batch.items():
            if key == "attention_mask":
                inputs[key] = {k: v.to(device) for k, v in value.items()}
            else:
                inputs[key] = value.to(
                    device, dtype=dtype if value.is_floating_point() else value.dtype
                )
        hidden = self.backbone(**inputs, use_cache=False).last_hidden_state
        return hidden[0, ends.to(device)].float().cpu(), usage

    @torch.inference_mode()
    def predict(self, request: DecisionRequest) -> Result:
        features, usage = self.encode(request)
        logits = self.head(features, list(request.questions.values()))
        probs = torch.softmax(logits / self.head.temperature, dim=-1)
        if not probs.isfinite().all():
            raise RuntimeError("Non-finite probabilities from the decision head")
        answers = {
            key: answer(q, row[: len(options(q))].tolist())
            for (key, q), row in zip(request.questions.items(), probs, strict=True)
        }
        return Result(answers=answers, usage=usage)

    def decide(self, *, input, questions) -> Result:
        return self.predict(DecisionRequest(input=input, questions=questions))
