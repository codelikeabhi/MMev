import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    Gemma4AudioConfig,
    Gemma4AudioFeatureExtractor,
    Gemma4Config,
    Gemma4ForConditionalGeneration,
    Gemma4ImageProcessor,
    Gemma4Processor,
    Gemma4TextConfig,
    Gemma4VideoProcessor,
    Gemma4VisionConfig,
    PreTrainedTokenizerFast,
)

from mmev import MMev
from mmev.packing import LETTERS


@pytest.fixture(scope="session")
def checkpoint(tmp_path_factory):
    """Tiny real Gemma towers, random weights and a local tokenizer. No network required."""
    folder = tmp_path_factory.mktemp("gemma")
    torch.manual_seed(0)
    vocab = [
        "<pad>",
        "<unk>",
        "<bos>",
        "<eos>",
        "<|image|>",
        "<|audio|>",
        "<|video|>",
        "<|image>",
        "<image|>",
        "<|audio>",
        "<audio|>",
        "Yes",
        "No",
        *LETTERS,
        "red",
        "blue",
        "good",
        "bad",
    ]
    tok = Tokenizer(models.WordLevel({k: i for i, k in enumerate(vocab)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="<pad>",
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        extra_special_tokens={
            "image_token": vocab[4],
            "audio_token": vocab[5],
            "boi_token": vocab[7],
            "eoi_token": vocab[8],
            "boa_token": vocab[9],
            "eoa_token": vocab[10],
        },
    )

    processor = Gemma4Processor(
        Gemma4AudioFeatureExtractor(),
        Gemma4ImageProcessor(),
        tokenizer,
        Gemma4VideoProcessor(),
        chat_template=(
            "<bos>{% set c = messages[0]['content'] %}{% if c is string %}{{ c }}"
            "{% else %}{% for block in c %}{% if block.type == 'text' %}{{ block.text }}"
            "{% else %}<|{{ block.type }}|>{% endif %}{% endfor %}{% endif %}"
            "<eos>{% if enable_thinking %}think{% endif %}"
        ),
    )
    cfg = Gemma4Config(
        text_config=Gemma4TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=48,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            global_head_dim=16,
            num_hidden_layers=4,
            layer_types=["sliding_attention", "full_attention"] * 2,
            num_kv_shared_layers=2,
            sliding_window=12,
            hidden_size_per_layer_input=4,
            vocab_size_per_layer_input=64,
        ),
        vision_config=Gemma4VisionConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=2,
            use_clipped_linears=False,
        ),
        audio_config=Gemma4AudioConfig(
            hidden_size=32,
            num_attention_heads=2,
            num_hidden_layers=1,
            use_clipped_linears=False,
            output_proj_dims=32,
        ),
        image_token_id=4,
        audio_token_id=5,
        video_token_id=6,
    )
    cfg._attn_implementation = {
        "text_config": "sdpa",
        "vision_config": "sdpa",
        "audio_config": "eager",
    }
    gen = Gemma4ForConditionalGeneration(cfg)
    gen.save_pretrained(folder)
    processor.save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def model(checkpoint):
    return MMev(model_path=checkpoint, device="cpu")


@pytest.fixture
def assert_answers_close():
    """Batch shape changes CPU reduction order. Keep each discrete decision exact."""

    def compare(actual, expected, *, atol):
        assert type(actual) is type(expected)
        assert actual.type == expected.type
        assert actual.confidence == pytest.approx(expected.confidence, abs=atol)
        if actual.type == "noul":
            assert (actual.noul > 0.5) == (expected.noul > 0.5)
            assert actual.noul == pytest.approx(expected.noul, abs=atol)
            return
        assert list(actual.probabilities) == list(expected.probabilities)
        assert actual.probabilities == pytest.approx(expected.probabilities, abs=atol)
        assert max(actual.probabilities, key=actual.probabilities.get) == max(
            expected.probabilities, key=expected.probabilities.get
        )
        if actual.type == "choice":
            assert actual.choice == expected.choice
        else:
            assert actual.legend == expected.legend
            assert actual.score == pytest.approx(expected.score, abs=atol)

    return compare
