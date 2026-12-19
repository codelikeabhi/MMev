# MMev

MMev is a local, open-source decision model for text, images, PDFs, audio and short videos. Ask several questions about the same input and get probabilities you can use in code. The model runs one forward pass and generates zero output tokens.

For example, a support system can check a damage report against a photo, pick a team and rate urgency in the same call. Each question sees the evidence and its own answer options. It cannot read the other questions.

## Run locally

Use Python 3.11–3.13. The first run downloads [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) from Hugging Face, about 10.3 GB. Allow additional memory for vision and attention. MMev automatically selects CUDA, Apple Metal (MPS) or CPU, in that order. CPU inference can be slow.

```sh
git clone https://github.com/codelikeabhi/MMev.git
cd MMev
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[serve]'
mmev decide examples/ticket.json
```

Use `--device cpu`, `--device mps` or `--device cuda` to choose a device. Pass `--model-path /path/to/gemma-4-E2B-it` to use a local copy of the checkpoint, tokenizer and processor offline. The same flags work on all commands.

## Ask questions from Python

```python
from mmev import Choice, MMev, Noul, Score, Text, media

model = MMev()
result = model.decide(
    input=[
        Text(text="The handle snapped when I opened the box. I need a replacement today."),
        media("delivery.jpg"),
    ],
    questions={
        "visible_damage": Noul(instructions="Does the photo show a broken handle?"),
        "team": Choice(
            instructions="Who should handle this request?",
            criteria={"returns": "Replacements or exchanges", "billing": "Payments or invoices"},
        ),
        "urgency": Score(
            instructions="When is a response needed?",
            criteria=["No deadline", "This week", "Today"],
        ),
    },
)
print(result.answers["team"].probabilities)
print(result.answers["visible_damage"].noul)
print(result.answers["urgency"].score)
```

| Question | Criteria | Answer |
| --- | --- | --- |
| `noul` | Optional `true_description` and `false_description` | Probability of yes |
| `choice` | Map of option keys to descriptions | Winning key and probability for each key |
| `score` | Ordered list of rubric levels | Expected zero-based level, probabilities and legend |

Each answer includes `confidence`, the largest option probability. For a binary decision this is the larger of P(yes) and P(no). A score with probabilities 0.1, 0.4 and 0.5 has expected level 1.4 and confidence 0.5. Choice keys are sorted before scoring, so reordering the JSON object leaves their positions unchanged. Ties go to the first key. Rubric order matters.

**The default head is uncalibrated.** Its probabilities are normalized over the allowed answers. Check calibration and error rates on your own data before relying on thresholds.

## HTTP

```sh
mmev serve --port 8009
```

In another terminal, run

```sh
curl -sS http://127.0.0.1:8009/v1/decisions \
  -H 'Content-Type: application/json' --data-binary @examples/ticket.json
```

The server exposes the same request at `/v1beta/decisions` and `/v1/systemone`. It also accepts a text or JSON `state` in place of `input`. JSON state is serialized as text. Omit `model` or set it to `"mmev"`. See [the example request](examples/ticket.json) and the running server's `/docs` page for the schema.

Use a string, one block or an ordered list of blocks for `input`. A text block has fields `type` and `text`. A media block has `type`, `mime_type` and standard base64 `data`. The Python helper `media(path)` reads the file on the client and constructs the block. The server accepts inline data only. It never resolves request URLs or file paths. It binds to loopback, processes one request at a time and has no authentication. Use it with trusted local clients.

| Block | Formats | Representation |
| --- | --- | --- |
| `image` | PNG, JPEG, WebP | RGB image with up to 140 vision tokens |
| `document` | PDF | Rendered pages plus embedded text, up to 8 pages |
| `audio` | WAV, MP3, FLAC, Ogg, M4A | Mono 16 kHz waveform through the audio encoder |
| `video` | MP4, MOV, WebM | Up to 8 timestamped frames plus the first audio track if present |

A request supports up to 64 questions, 2–26 alternatives per choice or score, and 6,144 tokens across the input and all question branches. Dense attention masks consume memory quadratically. On Apple Silicon, MMev keeps the per-layer embedding table on the CPU and processes long attention queries in chunks to limit GPU memory use.

The media limits are 16 MiB total decoded file bytes, 32 blocks, 12 images including pages and frames, and four audio tracks. Clips can be up to 30 seconds and videos up to 1,800 frames. Frame sampling can miss brief events. Fine print and small objects may be lost during resizing.

## How MMev works

1. Gemma encodes the input once. Each question follows it at the same logical starting position. Full and sliding attention masks allow each question to attend to the shared input and its own preceding tokens.
2. MMev reads the final hidden state for each question. A trainable 28-row projection starts from the backbone's tied embeddings for `No`, `Yes` and `A` through `Z`. It computes just the decision logits and applies Gemma's logit soft cap.
3. MMev masks unavailable options, divides by the fitted temperature if supplied and normalizes each distribution. The host code computes the typed values. There is no decoding loop or generated JSON to parse.

This is an independent implementation inspired by [Kev](https://github.com/jaredpalmer/kev), [TypeSafe's Jev interface](https://docs.typesafe.ai/introduction), [Archer Hume's architectural hypothesis](https://archerhume.com/posts/jevs-architecture-unmasked) and [Google's Decisions API](https://aistudio.google.com/docs/decisions-api). It uses its own model and request schema. It makes no claim to reproduce Jev's private architecture, proprietary weights or provider-specific confidence formulas. Bounding boxes and remote file uploads are outside this release.

## Tune the readout

Use JSONL with one request per line. Add a `label` to each question. Use a boolean for `noul`, an exact option key for `choice` or an integer level for `score`. For example,

```json
{"input":"I see two charges.","questions":{"billing":{"type":"noul","instructions":"Is this a billing issue?","label":true}}}
```

Keep training, calibration and final evaluation inputs disjoint. All three splits accept the same inline media as inference.

```sh
mmev fit --train data/train.jsonl --calibration data/calibration.jsonl --output checkpoints/team.safetensors
mmev evaluate data/test.jsonl --head checkpoints/team.safetensors
mmev serve --head checkpoints/team.safetensors
```

Training freezes the backbone, caches final question features in RAM and updates the readout by cross-entropy. The calibration step fits one temperature to held-out negative log likelihood. Omit `--train` to fit only the temperature. The saved file contains the small head and temperature. Use the same backbone revision for training and inference.

## Benchmarks

```sh
mmev benchmark jev-easy jev-original jev-hard
mmev benchmark kev-hard kev-devtools
mmev benchmark visual-image
mmev benchmark visual-video --limit 8
mmev benchmark esc10
```

The runner downloads selected public data into `.cache/mmev`. The visual tracks share a 624 MB archive. Each suite produces one JSON line with counts, accuracy, multiclass Brier score, negative log likelihood, ten-bin expected calibration error, per-type metrics and request latency. The timer includes media preprocessing and inference and excludes the model and dataset downloads.

- [JevBench by Benchmark Heaven](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public) provides 48 easy, 72 original and 111 hard public questions. Its private items and composite leaderboard score are excluded.
- [Kev](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals) provides the `hard-v1` and `devtools-v1` test sets. MMev follows Kev's all-source test protocol and excludes both records with the reused CodeReviewer ID. These suites are separate from the 14-dataset `breadth-v1` index.
- [VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench/tree/5937b606df041484205b4c8dc8373e283fc2b645) tests images and videos, preserving question groups and target distributions.
- [ESC-10](https://github.com/karolpiczak/ESC-50) uses all 80 recordings from fold 1 in a zero-shot, ten-class sound identification task.

With `--limit N`, the runner selects N evenly spaced records in file order, starting at index zero. It keeps every question in each selected record. Accuracy compares the most probable option with the most probable target, including ordinal questions. Brier score sums squared probability errors across options. Lower Brier, log loss and calibration error are better. Sample results describe only those records. They do not measure TypeSafe's [workflow evaluation](https://evals.typesafe.ai/) or the private Decision Index.

### Measured results

This run used the default zero-shot head at temperature 1.0, the pinned Gemma 4 E2B IT weights in bfloat16, PyTorch 2.16.0 and Transformers 5.27.1 on Apple Silicon (MPS). No benchmark labels were used for fitting. The commands above reproduce the selection. Only the video row is a sample, covering 8 of 294 videos. Questions about the same video share evidence.

| Suite | Inputs | Correct | Accuracy | Brier | Calibration error |
| --- | ---: | ---: | ---: | ---: | ---: |
| `jev-easy` | 48 | 48/48 | 100.0% | <0.001 | <0.001 |
| `jev-original` | 72 | 63/72 | 87.5% | 0.215 | 0.111 |
| `jev-hard` | 111 | 41/111 | 36.9% | 1.123 | 0.548 |
| `kev-devtools` | 898 | 560/1,071 | 52.3% | 0.918 | 0.458 |
| `kev-hard` | 700 | 399/1,088 | 36.7% | 1.043 | 0.477 |
| `visual-image` | 1,402 | 1,019/2,000 | 50.95% | 0.710 | 0.391 |
| `visual-video` | 8 | 122/210 | 58.1% | 0.750 | 0.354 |
| `esc10` | 80 | 11/80 | 13.75% | 1.034 | 0.240 |

**The default head is overconfident on hard questions.** On JevBench Hard it got 41 answers right. Kev-0.8B got 40 right with a much lower Brier score of 0.716. The one-question accuracy difference gives little reason to favor MMev. On ESC-10, uniform guessing would average 10% accuracy. Treat environmental sound classification as experimental.

### Published reference results

| Public selection | Kev-0.8B | Kev-4B | Jev 1.13.0 |
| --- | ---: | ---: | ---: |
| JevBench Original | 81.9% | 93.1% | 98.6% |
| JevBench Hard | 36.0% | 54.1% | — |
| Kev developer tooling | 63.7% | 75.6% | — |
| Kev Hard | 66.5% | 80.3% | — |

The JevBench public files match the dataset hashes in Kev's [0.8B](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jevbench-public/kev-08b-r15) and [4B](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jevbench-public/kev-4b-r10) reports. The [JevBench v1 results](https://github.com/fstandhartinger/jevbench/blob/609a664e81f46e03731600bd7bd9f1b7a61257c5/results/jevbench-v1-results.json) report Jev's accuracy on the 72 original public items. Jev's published hard tier includes private items.

The [Kev-0.8B](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/docs/model-cards/kev-0.8b.md) and [Kev-4B](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/docs/model-cards/kev-4b.md) cards report test results for the two Kev suites. Their Jev figures use development splits. Dashes mark cases without a matching published Jev score. The reference systems had different training and inference conditions. These numbers describe the systems as evaluated and cannot isolate the effect of architecture.

## License

[Apache 2.0](LICENSE) covers the MMev code. Model weights and benchmark data are downloaded separately under their respective terms.
