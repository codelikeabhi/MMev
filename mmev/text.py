"""Learn a fixed exit depth per choice task on a frozen BERT encoder."""

import hashlib
import json
from dataclasses import dataclass

import torch

from .model import resolve_model
from .schema import Choice
from .specialist import Ridge, Specialist, temperature

BGE = "BAAI/bge-small-en-v1.5"
BGE_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"


class BertTextEncoder:
    """Load only the requested transformer blocks. Mean-pool non-padding tokens."""

    kind = "text"

    def __init__(
        self,
        model=None,
        *,
        model_path=None,
        revision=None,
        offline=False,
        device="auto",
        layers=None,
        max_length=256,
    ):
        from transformers import AutoTokenizer, BertModel

        if not model_path and (model is None or model == BGE):
            model, revision = BGE, revision or BGE_REVISION
        source, settings, cfg, self.model_id, self.revision, self.device = resolve_model(
            model, model_path, revision, offline, device
        )
        if cfg.model_type != "bert" or cfg.is_decoder:
            raise ValueError("Expected a bidirectional BERT checkpoint")
        self.depth = cfg.num_hidden_layers
        self.layers = self.depth if layers is None else layers
        if type(self.layers) is not int or not 1 <= self.layers <= self.depth:
            raise ValueError("Invalid encoder depth")
        if type(max_length) is not int or not 3 <= max_length <= cfg.max_position_embeddings:
            raise ValueError("Invalid token budget")
        self.max_length = max_length
        cfg.num_hidden_layers = self.layers
        self.tokenizer = AutoTokenizer.from_pretrained(source, **settings)

        class Prefix(BertModel):
            _keys_to_ignore_on_load_unexpected = [r"pooler\.", r"encoder\.layer\."]

        tower, info = Prefix.from_pretrained(
            source,
            config=cfg,
            add_pooling_layer=False,
            output_loading_info=True,
            attn_implementation="eager",
            dtype=torch.float32,
            **settings,
        )
        if info["missing_keys"] or info.get("mismatched_keys"):
            raise ValueError("Incomplete encoder checkpoint")
        digest = hashlib.sha256(b"mmev-bert-masked-mean-v1")
        architecture = {
            k: v
            for k, v in cfg.to_dict().items()
            if not k.startswith("_") and k not in ("transformers_version", "dtype")
        }
        digest.update(json.dumps([architecture, max_length], sort_keys=True).encode())
        digest.update(self.tokenizer.backend_tokenizer.to_str().encode())
        for name, value in sorted(tower.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.contiguous().numpy())
        self.signature = digest.hexdigest()
        self.tower = tower.eval().requires_grad_(False).to(self.device)

    def tokens(self, texts):
        return self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length
        )

    @torch.inference_mode()
    def encode(self, texts, *, probe=False):
        if (
            not texts
            or isinstance(texts, str)
            or any(not isinstance(t, str) or not t.strip() for t in texts)
        ):
            raise ValueError("Expected a batch of non-empty texts")
        batch = self.tokens(texts).to(self.device)
        output = self.tower(**batch, output_hidden_states=probe)
        mask = batch.attention_mask.unsqueeze(-1).float()

        def pool(h):
            return (h * mask).sum(1) / mask.sum(1)

        if probe:
            return torch.stack([pool(h) for h in output.hidden_states[1:]], dim=1).cpu()
        return pool(output.last_hidden_state).cpu()

    def __call__(self, text):
        return self.encode([text])[0]


@dataclass
class ExitPlan:
    layers: int
    accuracies: list[float]
    selected: Specialist
    full: Specialist


def select_depth(accuracies, tolerance=0.005):
    """Shallowest depth within an absolute tolerance of the best validation accuracy."""
    if not accuracies or not 0 <= tolerance <= 1 or any(not 0 <= x <= 1 for x in accuracies):
        raise ValueError("Expected validation accuracies and tolerance between zero and one")
    cutoff = max(accuracies) - tolerance
    return next(i for i, a in enumerate(accuracies, 1) if a >= cutoff - 1e-12)


def fit_text(
    question: Choice, train, validation, calibration, *, tolerance=0.005, batch_size=32, **settings
):
    """Fit on (text, option key) pairs. Keep the test set outside this function."""
    if not isinstance(question, Choice) or batch_size < 1:
        raise ValueError("Expected a choice task and positive batch size")
    encoder = BertTextEncoder(**settings)
    if encoder.depth != encoder.layers:
        raise ValueError("Selection requires the full encoder")
    keys = list(question.criteria)
    seen = set()

    def features(rows):
        rows = sorted(rows, key=lambda row: len(row[0]))
        if not rows:
            raise ValueError("Each split needs labeled examples")
        texts, labels = zip(*rows, strict=True)
        # Identical token sequences (including after truncation) must stay in one partition.
        ids = encoder.tokenizer(list(texts), truncation=True, max_length=encoder.max_length)[
            "input_ids"
        ]
        unique = {tuple(seq) for seq in ids}
        if seen & unique:
            raise ValueError("Training, validation and calibration inputs overlap")
        seen.update(unique)
        x = torch.cat(
            [
                encoder.encode(list(texts[i : i + batch_size]), probe=True)
                for i in range(0, len(texts), batch_size)
            ]
        )
        return x, torch.tensor([keys.index(label) for label in labels])

    x, y = features(train)
    v, truth = features(validation)
    scores, heads = [], []
    for i in range(encoder.depth):
        head = Ridge.fit(x[:, i], y, len(keys))
        scores.append((head.logits(v[:, i]).argmax(1) == truth).sum().item() / len(v))
        heads.append(head)
    depth = select_depth(scores, tolerance)
    c, targets = features(calibration)

    def make(model):
        i = model.layers - 1
        return Specialist(model, question, heads[i], temperature(heads[i].logits(c[:, i]), targets))

    full = make(encoder)
    selected = full if depth == encoder.depth else make(BertTextEncoder(layers=depth, **settings))
    return ExitPlan(depth, scores, selected, full)
