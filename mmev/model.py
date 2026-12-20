"""Local decision engine with packed Gemma, portable Transformers and custom scoring."""

import hashlib
import warnings
from collections.abc import Callable, Mapping
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn

from . import transformers_backend as portable
from .checkpoint import HEAD, MANIFEST, PackedCheckpoint, packed_format
from .exits import audio_prefix, match_exits, read_exits
from .media import Part, decode
from .ordering import balance
from .packing import LETTERS, MAX_TOKENS, options, pack
from .schema import (
    Choice,
    ChoiceAnswer,
    DecisionRequest,
    Noul,
    NoulAnswer,
    PDFCalculation,
    Query,
    Result,
    ScoreAnswer,
)
from .support import Support
from .vision import match_probes, pool, read_probes

CHECKPOINT = "google/gemma-4-E2B-it"
REVISION = "4adf15748de9e1a0097b6274cee9c15836c41c37"


class _HostEmbedding(nn.Module):
    """Gather only the requested rows from the memory-mapped per-layer table."""

    def __init__(self, embedding):
        super().__init__()
        self.embedding = embedding

    def forward(self, ids):
        return self.embedding(ids.cpu()).to(ids.device)


def _chunked_attention(module, query, key, value, attention_mask, **kwargs):
    """Bound temporary attention storage on Metal without truncating the context."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if query.shape[2] <= 1024:
        return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)
    # Every query retains the full set of keys and its row of the packed mask.
    pieces = []
    for start in range(0, query.shape[2], 256):
        rows = slice(start, start + 256)
        output, _ = sdpa_attention_forward(
            module, query[:, :, rows], key, value, attention_mask[:, :, rows], **kwargs
        )
        pieces.append(output)
    return torch.cat(pieces, dim=1), None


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
    """Two binary rows and 26 choice/rubric rows initialized from the LM output head."""

    def __init__(self, embeddings, tokenizer, softcap, *, bias=None, packed=False):
        super().__init__()

        def code_id(code):
            for prefix in ("", " "):
                ids = tokenizer.encode(prefix + code, add_special_tokens=False)
                if (
                    len(ids) == 1
                    and ids[0] not in tokenizer.all_special_ids
                    and 0 <= ids[0] < embeddings.shape[0]
                ):
                    return ids[0]
            return None

        letters = [code_id(c) for c in LETTERS]
        if None in letters or len(set(letters)) != len(letters):
            raise ValueError(
                "Need distinct single-token A-Z codes. Use MMev.from_scorer for other tokenizers"
            )
        binary = [code_id("No"), code_id("Yes")]
        self.binary_letters = None in binary or len(set(binary + letters)) != 28
        if self.binary_letters and packed:
            raise ValueError("Packed Gemma requires distinct Yes and No tokens")
        ids = (letters[:2] if self.binary_letters else binary) + letters
        self.weight = nn.Parameter(embeddings.detach()[ids].float().cpu())
        self.register_buffer("original", self.weight.detach().clone(), persistent=False)
        self.support = None
        self.exits = nn.ModuleList()
        self.probes = nn.ModuleList()
        self.register_buffer("active", None)
        self.register_buffer("bias", bias.detach()[ids].float().cpu() if bias is not None else None)
        self.softcap = softcap
        self.register_buffer("temperature", torch.tensor(1.0))
        # Bind saved heads to the original vocabulary projection, even after training.
        self.signature = hashlib.sha256(
            self.weight.detach().numpy().tobytes()
            + (self.bias.numpy().tobytes() if self.bias is not None else b"")
            + str((ids, softcap)).encode()
        ).hexdigest()

    def forward(self, features, questions: list[Query], *, modalities=None):
        raw = nn.functional.linear(features, self.weight, self.bias)
        if self.support is not None:
            if self.active is not None:
                if modalities is None:
                    raise ValueError("This head requires the request modalities")
                codes = torch.tensor(
                    [Support.schema(modalities, q.type, q.criteria) for q in questions]
                )
            else:
                codes = torch.tensor([Support.code(q.type, len(options(q))) for q in questions])
            initial = nn.functional.linear(features, self.original, self.bias)
            factor = self.support(features, codes)
            if self.active is not None:
                factor = factor * self.active[modalities].reshape(-1, 1)
            raw = torch.lerp(initial, raw, factor)
        if self.softcap:
            raw = self.softcap * torch.tanh(raw / self.softcap)
        rows = []
        for row, q in zip(raw, questions, strict=True):
            rows.append(row[:2] if isinstance(q, Noul) else row[2 : 2 + len(q.criteria)])
        return nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-torch.inf)

    def save(self, path: str | Path):
        save_file(self.state_dict(), str(path), metadata=self.metadata)

    def load(self, path: str | Path):
        with safe_open(str(path), framework="pt") as f:
            stored = f.metadata() or {}
        legacy = stored == {"backbone": CHECKPOINT, "revision": REVISION}
        if stored != self.metadata and not (
            legacy
            and self.metadata["backend"] == "gemma"
            and (
                self.metadata["revision"] == "local"
                or (
                    self.metadata["backbone"] == CHECKPOINT
                    and self.metadata["revision"] == REVISION
                )
            )
        ):
            raise ValueError("Head and backbone differ. Fit a new head for this model and revision")
        if legacy and self.metadata["revision"] == "local":
            warnings.warn(
                "Legacy heads cannot verify the local Gemma revision. Check the original checkpoint before use.",
                stacklevel=2,
            )
        tensors = load_file(str(path))
        try:
            if "support.scale" in tensors:
                self.support = Support(
                    *(tensors[f"support.{k}"] for k in ("scale", "centers", "bounds", "codes"))
                )
                if self.support.scale.numel() != self.weight.shape[1]:
                    raise ValueError("Wrong support feature dimension")
            else:
                self.support = None
            self.active = tensors.get("active")
            if self.active is not None and (
                self.support is None
                or self.active.dtype != torch.bool
                or self.active.shape != (32,)
            ):
                raise ValueError("Invalid modality selection")
            self.exits = read_exits(tensors)
            self.probes = read_probes(tensors)
            self.load_state_dict(tensors)
        except (RuntimeError, KeyError) as exc:
            raise ValueError("Incompatible decision head tensors") from exc
        if (
            not self.temperature.isfinite()
            or self.temperature <= 0
            or not self.weight.isfinite().all()
            or (self.bias is not None and not self.bias.isfinite().all())
        ):
            raise ValueError("Invalid decision head")


def available_devices() -> dict[str, str]:
    """PyTorch device keys in automatic selection order, with their runtime names."""
    devices = {}
    if torch.cuda.is_available():
        # PyTorch also uses the cuda device namespace on ROCm builds.
        devices["cuda"] = "ROCm" if getattr(torch.version, "hip", None) else "CUDA"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        devices["mps"] = "Metal"
    if getattr(torch, "xpu", None) and torch.xpu.is_available():
        devices["xpu"] = "XPU"
    devices["cpu"] = "CPU"
    return devices


def resolve_model(model, model_path, revision, offline, device):
    from transformers import AutoConfig

    if model and model_path:
        raise ValueError("Choose either model or model_path")
    if device == "auto":
        device = next(iter(available_devices()))
    source = str(model_path or model or CHECKPOINT)
    local = bool(model_path) or Path(source).is_dir()
    if local and revision:
        raise ValueError("Revisions apply to Hub IDs only")
    if local and not Path(source).is_dir():
        raise ValueError("Local model directory does not exist")
    settings = {"local_files_only": local or offline, "trust_remote_code": False}
    if not local:
        settings["revision"] = revision or (REVISION if source == CHECKPOINT else "main")
    cfg = AutoConfig.from_pretrained(source, **settings)
    if not local:
        settings["revision"] = getattr(cfg, "_commit_hash", None) or settings["revision"]
    revision = settings.get("revision", "local")
    model_id = Path(source).resolve().name if local else source
    return source, settings, cfg, model_id, revision, torch.device(device)


class MMev:
    """Select the model at startup. Requests can never change the loaded weights."""

    balance_choices = False

    @classmethod
    def from_hub(
        cls,
        repo_id,
        *,
        revision,
        cache_dir=None,
        offline=False,
        device="auto",
        balance_choices=False,
    ):
        """Fetch a pinned MMev bundle, then use the same checksum-verified local loader."""
        import re

        from huggingface_hub import snapshot_download

        from .checkpoint import BACKBONE_FILES

        if not isinstance(revision, str) or not re.fullmatch("[0-9a-f]{40}", revision):
            raise ValueError("Use the full 40-character Hub commit hash")
        folder = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=offline,
            allow_patterns=[MANIFEST, HEAD, *BACKBONE_FILES],
        )
        return cls.from_pretrained(folder, device=device, balance_choices=balance_choices)

    @classmethod
    def from_pretrained(cls, path, *, device="auto", balance_choices=False):
        """Load a self-contained MMev checkpoint locally, without contacting the Hub."""
        if not (Path(path) / MANIFEST).is_file():
            raise ValueError("Expected a local MMev folder containing mmev.json")
        return cls(model_path=path, device=device, balance_choices=balance_choices, offline=True)

    def __init__(
        self,
        model=None,
        *,
        device="auto",
        model_path=None,
        head=None,
        revision=None,
        backend="auto",
        balance_choices=False,
        offline=False,
    ):
        from transformers import AttentionInterface, Gemma4Model

        if backend not in ("auto", "gemma", "transformers"):
            raise ValueError("Expected backend auto, gemma or transformers")
        self.balance_choices = balance_choices
        source, settings, cfg, self.model_id, self.revision, self.device = resolve_model(
            model, model_path, revision, offline, device
        )
        bundle = None
        if self.revision == "local" and any((Path(source) / f).exists() for f in (MANIFEST, HEAD)):
            if head is not None or backend == "transformers":
                raise ValueError("A packed MMev checkpoint already defines its head and backend")
            bundle = PackedCheckpoint.read(Path(source))
            head = Path(source) / HEAD
            self.model_id, self.revision = bundle.backbone, bundle.revision
            backend = "gemma"
        device = self.device
        native = (
            cfg.model_type == "gemma4"
            and getattr(cfg, "audio_config", None) is not None
            and getattr(cfg, "vision_config", None) is not None
            and not cfg.text_config.use_bidirectional_attention
            and cfg.text_config.tie_word_embeddings
        )
        if backend == "gemma" and not native:
            raise ValueError(
                "Packed scoring requires a compatible causal Gemma 4 audio/vision checkpoint"
            )
        if backend == "transformers" or not native:
            lm, processor = portable.load(source, cfg, settings)
            self._setup_transformers(lm, processor, self.device)
        else:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(source, **settings)
            metal = self.device.type == "mps"
            if metal:
                AttentionInterface.register("mmev_chunked", _chunked_attention)
            backbone = Gemma4Model.from_pretrained(
                source,
                config=cfg,
                dtype=torch.bfloat16,
                attn_implementation={
                    "text_config": "mmev_chunked" if metal else "sdpa",
                    "vision_config": "sdpa",
                    "audio_config": "eager",
                },
                **settings,
            )
            if metal:
                table = backbone.get_per_layer_input_embeddings()
                backbone.set_per_layer_input_embeddings(None)
                backbone.to(device)
                backbone.set_per_layer_input_embeddings(_HostEmbedding(table))
            else:
                backbone.to(device)
            self.backend = "gemma"
            self.processor = processor
            self.backbone = backbone.eval().requires_grad_(False)
            self.context_limit = MAX_TOKENS
            self.modalities = portable.modalities(processor)
            self.head = DecisionHead(
                backbone.get_input_embeddings().weight,
                processor.tokenizer,
                cfg.text_config.final_logit_softcapping,
                packed=True,
            )
        self._bind_head(head)
        if bundle and bundle.format != packed_format(self.head):
            raise ValueError("Checkpoint version does not match head")
        if self.head.probes:
            if self.backend != "gemma":
                raise ValueError("Vision probes require packed Gemma")
            width = self.backbone.vision_tower.config.hidden_size * 2
            if any(
                p.center.numel()
                not in (
                    (self.head.weight.shape[1],)
                    if p.question_only is not None
                    else (width, width + self.head.weight.shape[1])
                )
                for p in self.head.probes
            ):
                raise ValueError("Vision probe does not match the backbone")
        if self.head.exits:
            if self.backend != "gemma":
                raise ValueError("Audio exits require packed Gemma")
            cfg = self.backbone.audio_tower.config
            if any(
                route.depth > cfg.num_hidden_layers or route.center.numel() != 2 * cfg.hidden_size
                for route in self.head.exits
            ):
                raise ValueError("Audio exit does not match the backbone")
            # Preserve intermediate, pre-projection frames for packed requests
            # that include both a supported question and an arbitrary question.
            cfg.output_hidden_states = True
            cfg.tie_last_hidden_states = False
        if bundle:
            self.model_id, self.revision = bundle.name, bundle.files[HEAD]

    def _bind_head(self, path):
        self.head.metadata = {
            "backbone": self.model_id,
            "revision": self.revision,
            "backend": self.backend,
            "projection": self.head.signature,
        }
        if path:
            self.head.load(path)

    def _setup_transformers(self, lm, processor, device):
        projection = lm.get_output_embeddings()
        if (
            lm.config.is_encoder_decoder
            or lm.base_model is lm
            or not isinstance(projection, nn.Linear)
        ):
            raise ValueError(
                "Need a causal base model and linear output head. Use MMev.from_scorer for other architectures"
            )
        tokenizer = getattr(processor, "tokenizer", processor)
        self.backend = "transformers"
        self.processor = processor
        self.modalities = portable.modalities(processor)
        self.context_limit = portable.context_limit(lm.config, tokenizer)
        self.head = DecisionHead(
            projection.weight,
            tokenizer,
            getattr(lm.config.get_text_config(), "final_logit_softcapping", None),
            bias=projection.bias,
        )
        self.backbone = lm.base_model.eval()
        if device is not None:
            self.backbone.to(device)
        self.device = self.backbone.device

    @classmethod
    def from_transformers(cls, model, processor, *, name, revision="local", head=None):
        """Reuse an already loaded Transformers model on its existing device."""
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 256:
            raise ValueError("Provide a model name of 1–256 characters")
        self = cls.__new__(cls)
        self.model_id = name.strip()
        self.revision = revision
        self._setup_transformers(model, processor, None)
        self._bind_head(head)
        return self

    @classmethod
    def from_scorer(
        cls,
        name: str,
        score: Callable[[list[Part], Query], Mapping[str, float]],
        *,
        modalities=("text",),
        revision="local",
    ):
        """Adapt any model that returns one finite logit per allowed option."""
        if (
            not isinstance(name, str)
            or not 1 <= len(name.strip()) <= 256
            or not callable(score)
            or not modalities
            or set(modalities) - {"text", "image", "document", "audio", "video"}
        ):
            raise ValueError("Provide a score function and supported modalities")
        self = cls.__new__(cls)
        self.model_id = name.strip()
        self.revision = revision
        self.modalities = sorted(set(modalities))
        self.backend = "custom"
        self.scorer = score
        self.context_limit = None
        self.device = None
        self.head = None
        return self

    def info(self):
        head_hash = None
        if self.head is not None:
            digest = hashlib.sha256()
            for tensor in self.head.state_dict().values():
                digest.update(tensor.numpy().tobytes())
            head_hash = digest.hexdigest()
        return {
            "id": self.model_id,
            "revision": self.revision,
            "backend": self.backend,
            "modalities": self.modalities,
            "packed": self.backend == "gemma",
            "balance_choices": self.balance_choices,
            "max_tokens": self.context_limit,
            "device": str(self.device) if self.device else None,
            "temperature": self.head.temperature.item() if self.head is not None else None,
            "head_sha256": head_hash,
            **(
                {
                    "audio_exits": [
                        {"depth": r.depth, "question": r.question.model_dump()}
                        for r in self.head.exits
                    ]
                }
                if self.head and self.head.exits
                else {}
            ),
        }

    def _validate(self, request):
        if request.model not in ("mmev", self.model_id):
            raise ValueError("Requested model is not loaded. Check /v1/models")
        missing = {part.type for part in request.blocks} - set(self.modalities)
        if missing:
            raise ValueError("Unsupported input for this model: " + ", ".join(sorted(missing)))

    @torch.no_grad()
    def encode(self, request: DecisionRequest):
        self._validate(request)
        self._trim_device_cache()
        if self.backend == "transformers":
            return portable.encode(self, request)
        if self.backend == "custom":
            raise ValueError("Custom scorers own their training and calibration")
        features, usage, _ = self._packed(request, {})
        return features, usage

    def _trim_device_cache(self):
        # Variable-length requests can leave multiple GiB in the Metal allocator.
        if (
            self.device is not None
            and self.device.type == "mps"
            and torch.mps.driver_allocated_memory() - torch.mps.current_allocated_memory() > 2**30
        ):
            torch.mps.empty_cache()

    def _packed(self, request, routes, probes=None):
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
        if len(routes) == len(request.questions):
            audio = audio_prefix(
                self.backbone.audio_tower, inputs, {r.depth for r in routes.values()}
            )
            features = None
        else:
            output = self.backbone(**inputs, use_cache=False)
            features = output.last_hidden_state[0, ends.to(device)].float().cpu()
            audio = output.audio_outputs if routes else None
        early = {}
        if probes:
            visual = pool(output.image_outputs.last_hidden_state)
            for i, (name, q) in enumerate(request.questions.items()):
                if name in probes:
                    logits = self.head(
                        features[i : i + 1],
                        [q],
                        modalities=Support.modality([request.blocks[0].type]),
                    )[0]
                    early[name] = answer(q, probes[name](visual, features[i], logits).tolist())
        for name, route in routes.items():
            frames = (
                audio.last_hidden_state
                if audio.hidden_states is None
                else audio.hidden_states[route.depth]
            )
            probs = route(frames, audio.attention_mask)
            # Choice balancing rotates presentation order after validation.
            mapping = dict(zip(options(route.question), probs.tolist(), strict=True))
            q = request.questions[name]
            early[name] = answer(q, [mapping[k] for k in options(q)])
        return features, usage, early

    @torch.inference_mode()
    def predict(self, request: DecisionRequest, *, compare_pdf_percentages=False) -> Result:
        if self.balance_choices:
            if self.backend == "custom":
                raise ValueError("Option balancing requires a letter-based decision head")
            result = balance(request, self._predict)
        else:
            result = self._predict(request)
        if compare_pdf_percentages:
            from .numeric import compare_percentages

            for name, rule in compare_percentages(request).items():
                trace = PDFCalculation(
                    field=rule.field,
                    value=rule.value,
                    operator=rule.operator,
                    threshold=rule.threshold,
                    page=rule.page,
                    line=rule.line,
                    model_noul=result.answers[name].noul,
                )
                result.answers[name] = NoulAnswer(
                    noul=float(rule.result), confidence=1.0, calculation=trace
                )
        return result

    def _predict(self, request: DecisionRequest) -> Result:
        output_id = "mmev" if self.backend == "gemma" and request.model == "mmev" else self.model_id
        if self.backend == "custom":
            self._validate(request)
            parts = decode(request.blocks)
            if "audio" not in self.modalities and any(isinstance(p, np.ndarray) for p in parts):
                raise ValueError("A video soundtrack requires audio support")
            answers = {}
            for name, q in request.questions.items():
                scores = self.scorer(parts, q)
                keys = options(q)
                if not isinstance(scores, Mapping) or set(scores) != set(keys):
                    raise ValueError("Scorer must return exactly one logit per option")
                if any(not isinstance(v, Real) or isinstance(v, bool) for v in scores.values()):
                    raise ValueError("Scorer logits must be finite numbers")
                logits = torch.tensor([scores[k] for k in keys], dtype=torch.float64)
                if not logits.isfinite().all():
                    raise ValueError("Scorer logits must be finite numbers")
                answers[name] = answer(q, torch.softmax(logits, dim=0).tolist())
            return Result(model=output_id, answers=answers, usage=None)
        early = {}
        routes = match_exits(request, self.head.exits)
        # A trained correction is tied to presentation order. Applying it on only
        # one rotation would bias the other views of the same choice.
        probes = match_probes(request, self.head.probes)
        if self.balance_choices:
            probes = {
                k: v for k, v in probes.items() if not isinstance(request.questions[k], Choice)
            }
        if routes or probes:
            self._validate(request)
            self._trim_device_cache()
            features, usage, early = self._packed(request, routes, probes)
            if features is None:
                return Result(model=output_id, answers=early, usage=usage)
        else:
            features, usage = self.encode(request)
        logits = self.head(
            features,
            list(request.questions.values()),
            modalities=Support.modality(b.type for b in request.blocks),
        )
        probs = torch.softmax(logits / self.head.temperature, dim=-1)
        if not probs.isfinite().all():
            raise RuntimeError("Non-finite probabilities from the decision head")
        answers = {
            key: early.get(key) or answer(q, row[: len(options(q))].tolist())
            for (key, q), row in zip(request.questions.items(), probs, strict=True)
        }
        return Result(model=output_id, answers=answers, usage=usage)

    def decide(self, *, input, questions, compare_pdf_percentages=False) -> Result:
        return self.predict(
            DecisionRequest(input=input, questions=questions),
            compare_pdf_percentages=compare_pdf_percentages,
        )
