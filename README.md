# <img src="mmev/playground/mark.svg" width="57" alt=""> MMev

[![Checks](https://github.com/codelikeabhi/MMev/actions/workflows/checks.yml/badge.svg?branch=main)](https://github.com/codelikeabhi/MMev/actions/workflows/checks.yml)
[![Release](https://img.shields.io/github/v/release/codelikeabhi/MMev)](https://github.com/codelikeabhi/MMev/releases)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-v4%20Core-FFCC4D)](https://huggingface.co/abhishekdotai/MMev-Multimodal-E2B-v4-core)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**One decision workspace for text, images, audio, video and PDFs.** Combine files, ask several questions and compare answer probabilities. Load a compatible local model or try the included Gemma configuration.

**[Run V4 Core](#run-v4-core)** · [Open the Playground Locally](#run-locally) · [Bring Your Own Model](#bring-your-own-model) · [Multimodal Results](results/zero-shot/README.md) · [Wildlife Accuracy](results/wildlife/README.md) · [Research Credits](#research-credits) · [Release History](CHANGELOG.md)

## Run V4 Core

The [v4 Core research preview on Hugging Face](https://huggingface.co/abhishekdotai/MMev-Multimodal-E2B-v4-core) includes the trained decision layer and frozen Gemma backbone. In a Python 3.11+ virtual environment, install [MMev 0.6.0](https://github.com/codelikeabhi/MMev/releases/tag/v0.6.0) and download the pinned checkpoint (10.28 GB).

```sh
python -m pip install "mmev[serve,audio] @ https://github.com/codelikeabhi/MMev/releases/download/v0.6.0/mmev-0.6.0-py3-none-any.whl"
hf download abhishekdotai/MMev-Multimodal-E2B-v4-core --revision 0bec81a837852a84a2371bc5d71d41a4450d761e --local-dir checkpoints/MMev-Multimodal-E2B-v4-core
mmev playground --offline --model-path checkpoints/MMev-Multimodal-E2B-v4-core
```

Open the local address, select **MMev-Multimodal-E2B-v4-core** and run **Mixed Files**. On the bundled invoice and payment record, our run selected **Underpaid** (92.9%) and a **$75** balance. [Try the Python example](https://huggingface.co/abhishekdotai/MMev-Multimodal-E2B-v4-core#try-an-invoice-and-a-payment-together) or [classify a question on a PDF](results/flagship-v4/README.md#try-the-document-classifier).

## What Changed in the Research Checkpoint?

[**V4 Core**](results/flagship-v4/README.md) answered **281 of 360** decisions correctly on 280 additional rendered PDFs, up from 267 for v3 Core. The gain was 3.89 percentage points with a paired 95% interval of +1.67 to +6.11 points. Every net gain came from identifying the type of answer a question calls for. News and review decisions stayed unchanged. [Try the trained PDF question](results/flagship-v4/README.md#try-the-document-classifier).

![V4 Core confirmation and full v4 selection results](results/flagship-v4/documents.svg)

The [text experiments](results/flagship-v4/README.md#text-reasoning) found a cheaper way to reduce overconfidence. On another 144 questions, temperature scaling cut the Brier score from 0.768 to 0.622 without changing the top answer. [Budgeted review](results/flagship-v4/README.md#testing-a-token-budget) reached 162/231 on public JevBench, up from 154/231 with direct scoring. That result is exploratory because the rule was chosen after seeing the benchmark. Direct scoring remains the default. V4 Core is a research preview.

### Earlier multimodal improvements

The [v3 evaluation](results/flagship-v3/README.md) found **557/600** correct image decisions, up from 524 for v2. Reworded wildlife questions improved from **40 to 83 correct out of 120** through better routing. On 81 additional auction PDFs, the model alone answered 48 percentage questions correctly. With the optional calculator, the system answered 81 correctly. These are separate tests.

![Changes in visual, audio and PDF decision accuracy](results/flagship-v3/transfer.svg)

**V3 Core** keeps the image improvement and preserves v2’s general document layer. The experimental document probes gained eight answers on one panel and lost five on the other. [The JevBench comparison](results/competitors/README.md) covers the same 231 public text questions for MMev, Kev, Jev and Gemini Decision 1. Jev and Google results come exclusively from published measurements.

**Hardware coverage.** We physically tested the full checkpoint on Apple silicon with Metal. We have not physically tested it on Windows, Linux, NVIDIA, AMD, Intel or a CPU-only machine. The automated tests use small local fixtures. These hardware limits apply to the reported experiments.

## How Does One Checkpoint Perform Across Modalities?

On 1,426 new decisions with **no spoken digits**, our local MMev Multimodal E2B v2 candidate scored **77.3%**, up from **73.4%** for v1 and **73.8%** for the original Gemma projection. The paired gain over v1 was 3.9 percentage points with a 95% interval of +2.0 to +5.7. Wildlife audio and video account for most of the improvement over the original projection.

![MMev original, v1 and v2 accuracy on the same held-out evidence](results/flagship-v2/accuracy.svg)

The document average hides a weakness. V2 classified all 60 Treasury security types correctly but got only 30 of 60 percentage comparisons right. The [audit report](results/flagship-v2/README.md) includes regressions, data sources, uncertainty and the two separate stress tests. The [local checkpoint instructions](#local-multimodal-checkpoints) use a trained folder. The default playground still loads the original Gemma model.

## Run Locally

With [uv](https://docs.astral.sh/uv/), launch the multimodal playground from Windows PowerShell, a macOS terminal or a Linux shell. A CPU is enough to start. Larger models need enough memory for the weights and the input.

```sh
uvx --python 3.13 --from "mmev[serve,audio] @ https://github.com/codelikeabhi/MMev/archive/refs/heads/main.zip" mmev playground
```

Open [127.0.0.1:8010](http://127.0.0.1:8010/). The **Mixed Files** example shows a PDF invoice alongside a JSON payment. Inspect the files, change the questions, then select **Load and Run** to check whether the payment covers the invoice. The default [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) downloads about 10.3 GB on first load. You can connect a local model before downloading Gemma. Files stay on your computer.

### Switch Models

1. Select **Bring Your Own Model** or open the model menu in the header and choose **Add Local Model**.
2. Name the profile and enter the path to a compatible Transformers folder on the machine running MMev. For a trained audio classifier, choose **MMev audio classifier**, enter the `.safetensors` file path and optionally specify the encoder folder.
3. Choose the device and backend or leave them on **Automatic**. For general models you can also average choice orders. Choose **Save and Load**.
4. Reopen the menu to switch, configure or unload a model. Select **CPU** or **GPU** in the header to see how the model runs. **Formats and Limits** lists the files the active model accepts. Switching clears previous answers and keeps in-page drafts separate for general questions and fixed audio tasks.

**Automatic** uses the first accelerator available to the installed PyTorch build, then falls back to CPU if it detects none. The device menu lists only detected runtimes. If a checkpoint needs an unsupported operation or exceeds GPU memory, select **CPU** or choose a smaller checkpoint. Some audio classifiers use a CPU-only encoder.

The playground runs one model at a time across all connected tabs. It stores model paths and settings in `~/.cache/mmev/playground/profiles.json`. Removing a profile leaves the model files on disk. Use trusted local checkpoints. The [compatibility guide](#bring-your-own-model) describes supported architectures and the Python scorer interface.

### Install from Source

Use Python 3.11–3.13 for development, benchmarks or repeated local use. Clone the repository first.

```sh
git clone https://github.com/codelikeabhi/MMev.git
cd MMev
```

On Linux or macOS, use the virtual environment's Python.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[serve,audio]'
.venv/bin/mmev playground
```

On Windows, run these commands in PowerShell.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[serve,audio]'
.\.venv\Scripts\mmev.exe playground
```

To start with multiple checkpoints, use `mmev playground --model-path /path/to/model-a --model-path /path/to/model-b`. Use `--offline` for cached or local weights, `--cache PATH` for a separate profile and browser model directory, or `--port 8011` to change ports. Stop the server with **Ctrl+C**.

For a [fixed-model API](#http) with its own UI, use `mmev serve` on [port 8009](http://127.0.0.1:8009/). Model management is exclusive to `mmev playground`. Both bind to loopback. No API key is needed.

- Select **File Match → Compare a Field → Run Check**. Return to **Answers**, choose **Switch Record** and rerun the check. The chart stays the same while the second event moves across the equator.
- Choose **Mixed Files** to compare a PDF invoice with a JSON payment. In **Checks**, remove each file in turn and see which answers change.
- Try **Image**, **Audio**, **Video**, **PDF**, **Text**, **JSON** or **CSV**. Edit the questions, inspect probabilities and choose **Packed vs. Separate** to see how many tokens repeated reads cost. The [file tests](results/packed/README.md) cover 40 extensions.

### Compact Playground

Choose **Browser Models** in the footer or open [the compact playground](http://127.0.0.1:8010/compact/). On first use it downloads and verifies two bundles (about 130 MiB total) from GitHub Releases. The models run in the browser. Choose **Multimodal Playground** to return to joint decisions across files.

- Compare descriptions against photos, video frames or rendered PDF pages. A mixed upload produces one visual decision and a separate decision for each sound clip.
- Classify ten environmental sounds. The browser classifier got **79/80** held-out ESC-10 recordings right. It always picks one of the ten, even for unfamiliar sounds.
- Classify English text or JSON by topic, question type or entity. Compare the selected stopping layer with the full encoder.

We exercised [31 file fixtures](results/v0.5.0/README.md) across the browser and Python decoders. The compact playground accepts up to four media files totalling 32 MiB. Text opens separately. The main workspace supports joint questions across text, media, PDF text and video soundtracks.

## What Happens When the Same Information Arrives in Different Files?

On 100 pairs of September earthquakes, MMev correctly identified whether the two events were in the same hemisphere **85 times in JSON, 79 times in CSV and 50 times with a chart and a JSON record**. Changing the format exposed a specific failure. The joint model always said “Same” on the mixed files.

We tried a different approach on **100 new October pairs**. Asking for the hemisphere of each event separately and comparing the answers scored **100/100**, up from **50/100** with one joint question. This took two model passes and a more specific prompt. The test covers one matching task in 25 groups, each with four related pairs.

![MMev accuracy by source with 95% group bootstrap intervals, from wildlife recordings to two-file decisions](results/zero-shot/accuracy.svg)

The recent inputs have dates after the Gemma 4 weights were released. We used no task training on these examples. Earlier copies and base-model exposure to older benchmarks remain possible. Both methods predicted “Bird” for every wildlife recording, getting only **14/42** right. We have no matched results from Kev, Jev or Google Decisions on these files.

We then used those 42 recordings to train wildlife classifiers. On a [separate confirmation set](results/audio-transfer/README.md#wildlife), MMev with Perch identified **47 of 90** animal groups correctly. The general model got **30 of the same 90** right.

### Which Audio Features Transfer to New Observers?

On **150 new recordings from 150 different observers**, grouping Perch’s species scores improved wildlife classification from **116/150 (77.3%) to 131/150 (87.3%)**. Both classifiers trained on the same 222 earlier recordings. The change fixed 21 mistakes and introduced six. At 90% confidence, the new classifier accepted 82 recordings and got one wrong.

![Perch embedding and grouped species score accuracy by animal class](results/wildlife/accuracy.svg)

[Inspect the paired results and rebuild the classifier](results/wildlife/README.md) · [Review the frozen recording credits](benchmarks/wildlife_holdout.json)

[Inspect the sources, paired errors and uncertainty](results/zero-shot/README.md) · [Download and score the same inputs](results/zero-shot/README.md#reproduce) · [Compare on Kev’s text benchmark](results/transfer-v4/README.md)

### How Does MMev Compare on Kev’s Transfer Benchmark?

![Accuracy by source across 656 clean transfer-v4 test decisions](results/transfer-v4/test.svg)

**MMev scored 555/656 (84.60%) on transfer-v4 test**, up from 508/656 (77.44%) with the same frozen Qwen3.5 9B model and calendar helper. An optional [policy interpreter](mmev/policy.py) fixed 51 decisions and broke four. On rules with exceptions, accuracy went from 13/32 to 32/32. Scores on the six general language tasks stayed the same.

Kev reported **550** correct for 4B, **559** for 9B and **583** for 27B. MMev used extra inference for policy translation and we had already seen the baseline test results. These counts alone cannot establish a reliable lead over Kev 4B.

On [matched development examples](results/transfer-v4/README.md#development-comparison), MMev scored **155/160** on four decision-v2 policy families versus Jev’s **141/160**. The lead came from return-window calculations and was already present in the calendar baseline. Jev scored higher on transfer-v4 and When2Call. We have no matched Jev or Google Decisions test score.

[Try a policy in Python](results/transfer-v4/README.md#try-a-policy) · [Inspect the paired test results, calibration and second benchmark](results/transfer-v4/README.md#policy-results)

### How Much of a Model Does a Decision Need?

MMev learns one stopping layer per classification task. Try your own English text in the browser and enable **Also run all 12 layers** to inspect a disagreement. The first text decision loads roughly 63–73 MB from localhost, depending on the task. Press **Ctrl / ⌘ + Enter** to run again.

| External test | Selected exit | Accuracy | Full depth | Fixed / broken |
| --- | ---: | ---: | ---: | ---: |
| TREC question type · 500 | 9 / 12 | **95.20%** | 91.60% | 22 / 4 |
| AG News · 7,600 | 10 / 12 | 89.28% | 89.33% | 167 / 171 |
| DBpedia · 70,000 | 7 / 12 | **96.48%** | 95.24% | 2,182 / 1,311 |

Both arms use the same frozen BGE Small checkpoint and the same labeled training examples. Accuracy rose on TREC and DBpedia. The AG News difference was inconclusive. These are supervised tasks with fixed options. [Inspect test accuracy at all 12 layers](results/v0.4.0/README.md#test-accuracy-by-layer) or [see the independent test protocol and uncertainty](results/v0.4.0/README.md).

### Audio and Vision Results

We tested small, supervised classifiers on **780 recordings** held out from fitting. Each classifier answers one fixed question.

![Accuracy on 180 wildlife recordings and 600 spoken digits, with separate first and confirmation results](results/audio-transfer/accuracy.svg)

- **Spoken digits.** After training on 300 FSDD clips, MMev recognized **600/600** sampled AudioMNIST digits across 60 speakers. Direct prompting got 292/600 and averaging option orders got 426/600. Three, five and twelve Gemma audio layers all reached the same accuracy. The pretrained model’s exposure to AudioMNIST is unknown.
- **Wildlife.** Perch scored 68/90 in the first comparison and **47/90** on recordings from 90 new observers. The confirmation gain over direct prompting was **18.9 percentage points** (paired 95% interval +6.7 to +31.1). Eight of 37 predictions above the 90% confidence threshold were wrong.

[Inspect the errors and sampling protocol](results/audio-transfer/README.md) · [Rebuild the classifiers and try them locally](results/audio-transfer/README.md#reproduce)

| Finding | How to try it |
| --- | --- |
| **78/80 held-out sounds** with a supervised ESC-10 classifier. Three frozen Gemma audio blocks and a 99 KB readout handle ten labels without running the language model. | [Classify a sound](#classify-a-sound-without-running-the-language-model) |
| **40/80 → 72/80 under added white noise** with an experimental second head. Clean accuracy fell from 78/80 to 75/80. | [Noise stress tests](results/v0.3.0/README.md#stress-tests-and-the-experimental-head) |
| **Better probability estimates on 1,083 image questions.** Balancing option positions reduced Brier score from 0.690 to 0.522. It fixed 76 errors and introduced 69. The accuracy change was inconclusive. | [Balance choice positions](#balance-multiple-choice-positions) |

**Why compare individual decisions?** In a [matched test](#check-a-model-change) on JevBench Hard, Gemma and Qwen each accepted 82 decisions at 90% confidence and got 49 of them wrong. Switching to Qwen introduced **24 newly accepted errors**. The overall error rate stayed identical.

Try [the four-image example](examples/swap.py) after installation. Two simple classifiers each score 75%. MMev identifies exactly which image regressed. No model download is needed for this example.

## Command Line

```sh
mmev decide examples/ticket.json
mmev decide examples/ticket.json --model Qwen/Qwen3-1.7B
mmev decide examples/ticket.json --model-path /path/to/local/checkpoint
```

Use `--device cpu`, `--device cuda` (CUDA or ROCm), `--device mps` (Metal) or `--device xpu` (Intel GPU) to choose a device supported by your PyTorch installation. Pin a Hub commit with `--revision`. Use `--offline` to require cached model files. A local directory must contain the checkpoint, tokenizer and any required processor. Public benchmark data downloads are separate.

## Classify a Sound Without Running the Language Model

The [ESC-10 specialist](results/v0.3.0/README.md) answers one question about one audio clip. It recognizes chainsaws, ticking clocks, crackling fire, crying babies, dogs, helicopters, rain, roosters, sea waves and sneezing. It always chooses among these labels, even for speech, silence or unknown sounds.

Download the 99,072-byte readout from [the release](https://github.com/codelikeabhi/MMev/releases/tag/v0.3.0). Gemma's original weights are a separate requirement. The first Hub download can still be about 10.3 GB. Inference uses only three audio blocks plus the input projection.

```sh
curl -fL -o esc10.safetensors https://github.com/codelikeabhi/MMev/releases/download/v0.3.0/esc10-gemma4-e2b-v1.safetensors
mmev classify-audio recording.wav --audio-head esc10.safetensors
mmev audit --suite esc10 --esc-fold 5 --audio-head esc10.safetensors
```

For this head, folds 1–4 are training data. **Use fold 5 for evaluation.** The original zero-shot ESC-10 benchmark defaults to fold 1.

The [experimental noise-trained head](https://github.com/codelikeabhi/MMev/releases/download/v0.3.0/esc10-gemma4-e2b-noise-v1.safetensors) uses the same commands with a different filename. Both heads misclassified silence as a dog. Test the input conditions and unsupported sounds you expect in practice.

For your own task, prepare two disjoint [labeled JSONL](#tune-the-readout) files. Each example needs one audio block, the same single choice question and a label. Provide training examples for every class. Keep recordings from the same source in one split. Reserve a third split for evaluation.

```sh
mmev fit-audio --train data/train.jsonl --calibration data/calibration.jsonl --output runs/audio.safetensors
mmev classify-audio recording.wav --audio-head runs/audio.safetensors
mmev evaluate data/test.jsonl --audio-head runs/audio.safetensors
mmev serve --audio-head runs/audio.safetensors
```

Add `--noise-augment` to `fit-audio` to include one noisy copy per training clip. Calibration inputs stay unchanged. The saved artifact contains a question, option descriptions, feature statistics, fitted weights and temperature. Review it before sharing. Serving enforces the trained question and options. The Python [Specialist](mmev/specialist.py) also accepts your own frozen encoder with a `kind` of `text`, `image` or `audio`, a stable `signature` identifying its preprocessing and weights, and a callable that maps one decoded input to a finite feature vector.

### Choose an Audio Layer for Your Task

To select a depth using only the training data, give each labeled JSONL row a top-level `fold` (integer or nonempty string). Assign related clips the same `group_id` and fold. Use at least two folds. Each time one fold is held out, the remaining rows must cover every class. MMev rejects repeated decoded audio and groups that cross folds.

```sh
mmev fit-audio --train data/folded.jsonl --select-depth --output runs/custom.safetensors
mmev evaluate data/test.jsonl --audio-head runs/custom.safetensors
mmev serve --audio-head runs/custom.safetensors
```

MMev chooses the shallowest layer with the best held-out accuracy across folds. It fits the temperature on those predictions, refits the classifier on all training clips and loads just the selected prefix for inference. Keep a separate test set to measure accuracy after selection.

For a frozen CPU sound encoder, install `python -m pip install -e '.[audio,serve]'` and replace `--select-depth` with `--sound-model perch` or `--sound-model yamnet`. The saved head identifies the encoder. Perch averages embeddings across five-second windows for longer clips. We [tested how much listening longer helped](results/audio-transfer/README.md#does-listening-longer-help) on the same wildlife recordings. Noise augmentation requires the separate `--calibration` option.

For Perch, `--label-groups groups.json` adds a mapping from names to disjoint lists of at least three zero-based species output indices each. The classifier retains the top three scores in each group relative to the mean of the group peaks. The saved head includes the mapping. [Reproduce the wildlife benchmark](results/wildlife/README.md#reproduce) to create an example mapping and classifier.

## Balance Multiple-Choice Positions

```sh
mmev decide examples/ticket.json --balance-choices
mmev audit data/test.jsonl --balance-choices --against runs/baseline.json
```

In Python use `MMev(balance_choices=True)`. A four-option choice creates four rotated question branches. MMev averages the probabilities for each original option key. Binary questions and ordered rubrics keep their original presentation. Packed Gemma shares the input across branches when they fit. Large batches split and pay the repeated input cost. Portable Transformers run one pass per branch. A single oversized question still fails.

This is optional. The method helped the image pilot and hurt sound recognition. Measure the [trade-offs](results/v0.3.0/README.md) on a representative split before enabling it. For the second command, create a baseline on the same JSONL file and cutoff using `mmev audit data/test.jsonl --save runs/baseline.json`.

## Check a Model Change

Run the same labeled questions against the current model and the candidate. Each process loads just one model. These commands reproduce the comparison above on the public [JevBench Hard](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public) split.

```sh
mmev audit --suite jev-hard --threshold 0.90 --save runs/baseline.json
mmev audit --suite jev-hard --threshold 0.90 --against runs/baseline.json \
  --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --save runs/candidate.json --max-new-errors 0 --min-coverage 0.70
```

The second command is expected to exit **1** because the candidate introduces errors. The audit simulates accepting a question when its maximum option probability meets the threshold. Lower-confidence questions go to review. It never executes a downstream action. Use `--server-port 8009` to audit an existing loopback server instead of loading weights.

| Public selection | Questions | Gemma correct | Qwen correct | Gemma errors / accepted | Qwen errors / accepted | Newly accepted errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JevBench Easy | 48 | 48 | 47 | 0 / 48 | 1 / 46 | 1 |
| JevBench Original | 72 | 63 | 37 | 6 / 66 | 23 / 57 | 23 |
| JevBench Hard | 111 | 41 | 40 | 49 / 82 | 49 / 82 | 24 |
| Kev Hard, `--limit 100` | 153 | 53 | 51 | 45 / 87 | 45 / 74 | 28 |

These runs used Apple Metal, the packed Gemma default and the portable Qwen3-1.7B backend with unfitted heads. Both use the same 0.90 cutoff. This compares the complete scoring setups, including their different prompts and tokenizers. Qwen here is a base for direct option scoring, separate from Kev's fine-tuned models. Hardware and library versions can affect close decisions.

- `--max-new-errors` counts wrong answers the candidate accepts where the reference was correct or sent the question to review. Of the 24 on Hard, 15 were previously correct and 9 were already wrong but below threshold. The report lists one-based record and question positions.
- `--min-coverage` limits how much work can go to review. `--max-error-rate` limits errors among accepted answers and fails if there are none to evaluate. These are observed rates on a finite sample. Choose thresholds on separate calibration data.
- Replace `--suite jev-hard` with your [labeled JSONL](#tune-the-readout). To test evidence changes, give exactly two different inputs the same top-level `pair_id` and identical ordered questions. Change the labels that should change. MMev counts missed changes, unexpected changes and pairs with both answers correct. `--min-pair-accuracy` applies to that last fraction across question pairs. The full `jev-original` suite automatically groups its 36 same-label pairs.
- An unmet limit exits 1. Invalid cases, unmatched inputs or labels, and different thresholds reject the comparison. Without limits, an audit reports results only. Reports use a dataset digest and numeric predictions. They omit raw requests, media, labels and question names. Keep reports private because prediction data can still be sensitive. `--save` requires a new path.

## Bring Your Own Model

Use [Models → Add Local Model](#switch-models) to switch checkpoints in the playground. The UI supports local Transformers folders with `config.json`, tokenizer or processor files, and `model.safetensors` or its sharded index. Use Python for custom scoring functions.

| Integration | When to use it | Execution |
| --- | --- | --- |
| `MMev()` | Compatible causal Gemma 4 checkpoint with tied embeddings and vision and audio towers | One packed pass for all questions |
| `MMev("Qwen/Qwen3-1.7B")` | Supported Transformers causal language model | One independent pass per question, repeated input included in usage |
| `MMev.from_transformers(lm, processor, name="my-model")` | An already loaded model and tokenizer or multimodal processor | Uses the existing model device |
| `MMev.from_scorer(name, score, modalities=["text"])` | A classifier, custom runtime or other model that can score the options | One callback per question, `usage` is null |

Automatic selection uses the packed path for compatible Gemma checkpoints. Force a path with `--backend gemma` or `--backend transformers`. The portable path requires a causal base exposing final hidden states, a linear vocabulary projection and distinct single-token A–Z codes. It uses A/B when Yes/No are unavailable. Multimodal inputs need a compatible processor, chat template, media placeholders and features. Text-only models reject attachments. Video uses sampled images and requires audio support when a soundtrack is present. Remote model code stays disabled.

For other architectures, follow [the scorer example](examples/swap.py). The callback receives decoded strings, RGB images or 16 kHz mono NumPy waveforms in input order and one typed question. Return a mapping from every key in `mmev.packing.options(question)` to a finite, unnormalized logit. Keys are `"false"` and `"true"`, the choice keys, or zero-based level strings. MMev applies softmax. The adapter owns its model's calibration and input limits. Use `mmev.audit.audit(model, examples, against=previous_report)` for the same comparison from Python.

## Ask Questions from Python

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

The server exposes the same request at `/v1beta/decisions` and `/v1/systemone`. It also accepts a text or JSON `state` in place of `input`. JSON state is serialized as text. Use `GET /v1/models` or Python's `model.info()` to inspect the loaded model and supported inputs. Omit `model`, set it to `"mmev"` or pass the loaded ID. Decision requests cannot load new weights. See [the example request](examples/ticket.json) and the running server's `/docs` page for the schema.

`POST /v1/compare` takes the same request with at least two input blocks. MMev scores each block independently and returns each result, the winning labels and the probability that independent draws would all match. For example, use this to check the currency on an invoice against a payment record. See the [two-file experiment](results/zero-shot/README.md) for how to interpret overlap. Use `POST /v1/decisions?rotate=key` to move the first option of one choice question to the end on an unbalanced letter-based model.

Use a string, one block or an ordered list of blocks for `input`. A text block has fields `type` and `text`. A media block has `type`, `mime_type` and standard base64 `data`. The Python helper `media(path)` reads the file on the client and constructs the block. The server accepts inline data only. It never resolves request URLs or file paths. It binds to loopback, processes one request at a time and has no authentication. Use it with trusted local clients.

| Block | Formats | Representation |
| --- | --- | --- |
| `image` | PNG, JPEG, WebP, HEIC, HEIF, BMP, GIF, TIFF | RGB image, up to 140 vision tokens on packed Gemma |
| `document` | PDF | Rendered pages plus embedded text, up to 8 pages |
| `audio` | WAV, MP3, AIFF, AAC, Ogg, FLAC, M4A, Opus, WebM, raw L16, A-law, μ-law | Mono 16 kHz waveform through the audio encoder |
| `video` | MP4, MPEG, MOV, AVI, WebM, WMV, FLV, 3GP | Up to 8 timestamped frames plus the first audio track if present |

A request supports up to 64 questions and 2–26 alternatives per choice or score. Packed Gemma allows 6,144 tokens across the input and all question branches. The portable backend applies the smaller of 6,144 and the model context limit to each question with its input. Dense attention masks consume memory quadratically. On Apple Silicon, packed Gemma keeps the per-layer embedding table on the CPU and processes long attention queries in chunks to limit GPU memory use.

The media limits are 16 MiB total decoded file bytes, 32 blocks, 12 images including pages and frames, and four audio tracks. Clips can be up to 30 seconds and videos up to 1,800 frames. Frame sampling can miss brief events. Fine print and small objects may be lost during resizing.

## How Packed Gemma Works

1. Gemma encodes the input once. Each question follows it at the same logical starting position. Full and sliding attention masks allow each question to attend to the shared input and its own preceding tokens.
2. MMev reads the final hidden state for each question. A trainable 28-row projection starts from the backbone's tied embeddings for `No`, `Yes` and `A` through `Z`. It computes just the decision logits and applies Gemma's logit soft cap.
3. MMev masks unavailable options, divides by the fitted temperature if supplied and normalizes each distribution. The host code computes the typed values. There is no decoding loop or generated JSON to parse.

This is an independent implementation inspired by [Kev](https://github.com/jaredpalmer/kev), [TypeSafe's Jev interface](https://docs.typesafe.ai/introduction), [Archer Hume's architectural hypothesis](https://archerhume.com/posts/jevs-architecture-unmasked) and [Google's Decisions API](https://aistudio.google.com/docs/decisions-api). It uses its own model and request schema. It makes no claim to reproduce Jev's private architecture, proprietary weights or provider-specific confidence formulas. Bounding boxes and remote file uploads are outside this release.

## Local Multimodal Checkpoints

MMev 0.6.0 loads trained folders containing a frozen Gemma backbone, processor, tokenizer, `decision.safetensors` and a file manifest in `mmev.json`. Loading verifies the file checksums. Keep the whole folder together when moving it. Generic Transformers loaders read the backbone alone.

```python
from mmev import MMev, media

model = MMev.from_pretrained("checkpoints/MMev-Multimodal-E2B-v4-core")
result = model.decide(
    input=[media("mmev/playground/samples/invoice.pdf"), media("mmev/playground/samples/payment.json")],
    questions={"paid": {"type": "noul", "instructions": "Does the payment cover the invoice?"}},
)
print(model.info()["head_sha256"], result.answers["paid"])
```

Run `mmev playground --offline --model-path checkpoints/MMev-Multimodal-E2B-v4-core` or select the folder under **Add Local Model**. The standalone folder requires about 10.3 GB. For a Hub repository containing a complete MMev bundle, use `MMev.from_hub(repo_id, revision=commit_hash)` with a full 40-character commit hash. The loader requests just the eight runtime files and verifies the manifest.

### Calculate PDF Percentages

Attach one PDF, enable **Calculate PDF Percentages**, and quote the row label in a Yes / No question. The playground shows the extracted value, page, text line and the model’s original probability. Leave the switch off for model-only scores.

```python
result = model.decide(
    input=media("report.pdf"),
    questions={"rate": {"type": "noul", "instructions": "Is 'Discount' at least 5%?"}},
    compare_pdf_percentages=True,
)
answer = result.answers["rate"]
print(answer.calculation, answer.noul)
```

The HTTP equivalent is `POST /v1/decisions?compare_pdf_percentages=true`. For a unique supported row, an exact decimal comparison returns 0 or 1. The confidence of 1 describes the arithmetic conditional on the extracted value. Check the PDF against the text layer, which may be hidden or inconsistent with the rendered page. An absent `calculation` means the model answered, including for ambiguous layouts, scans, mixed inputs and unsupported wording.

### Train and Verify v2

The [v2 recipe](benchmarks/flagship_v2.py) uses 4,740 training decisions, 1,332 development decisions and 704 for calibration. It limits the shared update to supported inputs. For multiple choice it checks the input modalities and option vocabulary as well as the representation. Standalone images and PDFs keep the original projection. The [audit instructions](results/flagship-v2/README.md#reproduce) cover the optional v1 comparison, grouped intervals and API replay.

```sh
python -m pip install -e ".[flagship,serve]"
python benchmarks/flagship_v2.py --prepare --model-path models/gemma --output checkpoints/MMev-Multimodal-E2B-v2
python benchmarks/release_audit.py --prepare --model-path checkpoints/MMev-Multimodal-E2B-v2 --report runs/v2.json --require-pass
```

Use an original [Gemma 4 E2B IT folder](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) at `models/gemma`. The source data, frozen features and weights stay outside Git.

With one audio recording and no text context, select **Add a Trained Audio Question**. The runtime checks the meaning of the question and options against a small set of supported English forms. For spoken digits, environmental sounds and wildlife, v2 selected layers 5, 8 and 11 respectively. One matching task skips the remaining audio layers and the language model. Several matching tasks at different depths share a full audio pass. You can ask “What number did the speaker say?” with the ten digit names, or “Is the spoken digit seven?” for the corresponding probability. Explicit option descriptions define the labels, even with opaque keys. Binary answers assume one dominant class from the trained set. Unknown instructions, incomplete option sets, additional text and mixed files use the general model. In Python, inspect `model.info()["audio_exits"]` for the fitted schemas.

### Train and Verify v4 Core

Use a complete v3 Core folder from the recipe below. The [v4 experiment](results/flagship-v4/README.md) adds a classifier for the TREC question type on single PDFs. It requires the complete trained schema. Training downloads pinned public datasets and keeps them in a local cache.

```sh
python benchmarks/flagship_v4.py --model-path checkpoints/MMev-Multimodal-E2B-v3-core --output checkpoints/MMev-Multimodal-E2B-v4-core
mmev playground --offline --model-path checkpoints/MMev-Multimodal-E2B-v4-core
```

### Train and Verify v3

Start with the complete v2 folder and its private training data cache. Run [the visual training script](benchmarks/flagship_v3.py) and [test the result](results/flagship-v3/README.md#reproduce). V3 Core is the default training recipe. Add `--experimental-documents` and use a different output folder to replicate the full research configuration. The image and document classifiers reuse the vision tokens in the same forward pass. Each learned correction requires one input file and a matching ordered question schema. New tasks retain the general decision layer.

```sh
python benchmarks/flagship_v3.py --model-path checkpoints/MMev-Multimodal-E2B-v2 --output checkpoints/MMev-Multimodal-E2B-v3-core
mmev playground --offline --model-path checkpoints/MMev-Multimodal-E2B-v3-core
```

To try the trained image classifier, attach one image and paste this question into **Edit JSON**. The image classifier assumes one of these ten subjects.

```json
{
  "subject": {
    "type": "choice",
    "instructions": "What is the main subject in this image?",
    "criteria": {
      "airplane": null, "automobile": null, "bird": null, "cat": null, "deer": null,
      "dog": null, "frog": null, "horse": null, "ship": null, "truck": null
    }
  }
}
```

### Train and Evaluate a Shared Decision Layer

The [training recipe](benchmarks/flagship.py) fits one regularized update across text, images, video, audio and PDFs. It learns which representations resemble training examples of the same question type and option count. A close match uses more of the update. A distant match keeps the original logits. Both paths share one encoder pass and a fitted temperature. This estimates familiarity, not the probability that a decision is correct.

Install the optional benchmark dependencies with `python -m pip install -e ".[flagship,serve]"`. Supply the original [pinned Gemma checkpoint](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) in a local folder. The following commands download additional datasets and write private features and reports under the cache and output directories.

```sh
python benchmarks/flagship.py train --prepare --model-path models/gemma --output checkpoints/MMev-Multimodal-E2B-v1 --report runs/fit.json
python benchmarks/flagship.py evaluate --prepare --model-path checkpoints/MMev-Multimodal-E2B-v1 --report runs/evaluation.json
```

The [data recipe](benchmarks/flagship_data.py) combines [Kev decision-v2](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals/decision-v2), [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html), [ESC-10](https://github.com/karolpiczak/ESC-50), [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset), [UCF101](https://www.crcv.ucf.edu/data/UCF101.php) and generated pairs. The evaluation separates constructed tasks with reused evidence from the primary confirmation score. Grouped bootstrap intervals resample speakers, video groups and related questions together. See the [external sources](results/zero-shot/README.md) and [audio sources](results/audio-transfer/README.md) for provenance and limitations.

## Tune the Readout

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

Training freezes the backbone, caches final question features in RAM and updates the readout by cross-entropy. The calibration step fits one temperature to held-out negative log likelihood. Omit `--train` to fit only the temperature. The saved file contains the small head and temperature. Reuse the model ID, revision and backend for inference. New heads also check a fingerprint of the original output projection. Keep local checkpoint directories versioned because this check covers only the selected output rows.

### What Calibration Changed

For a reproducible stress test, use JevBench Original for calibration and reserve Easy and Hard for evaluation. This changes the role of the Original split. Exclude it from any subsequent performance claim about this fitted head.

```sh
mmev fit --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --calibration-suite jev-original --output runs/temperature.safetensors
mmev audit --model Qwen/Qwen3-1.7B --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
  --head runs/temperature.safetensors --suite jev-hard --threshold 0.90 --min-coverage 0.70
```

The fitted temperature reached the upper bound of 8. The winning options stayed the same. On Hard the ten-bin calibration error fell from 0.534 to 0.174, but coverage fell from 82/111 to **0/111**. The coverage check fails and the accepted error rate is undefined. On Easy the calibration error rose from 0.028 to 0.176 and coverage fell from 46/48 to 10/48. A threshold needs validation on the intended workload, including the amount of review it creates.

## Benchmarks

```sh
mmev benchmark jev-easy jev-original jev-hard
mmev benchmark kev-hard kev-devtools
mmev benchmark visual-image
mmev benchmark visual-video --limit 8
mmev benchmark esc10
```

To change the ESC-10 fold, pass `--esc-fold 5` or another fold number from 1 to 5. The runner downloads selected public data into `.cache/mmev`. The visual tracks share a 624 MB archive. Each suite produces one JSON line with counts, accuracy, multiclass Brier score, negative log likelihood, ten-bin expected calibration error, per-type metrics and request latency. The timer includes media preprocessing and inference and excludes the model and dataset downloads.

- [JevBench by Benchmark Heaven](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public) provides 48 easy, 72 original and 111 hard public questions. Its private items and composite leaderboard score are excluded.
- [Kev](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals) provides the `hard-v1` and `devtools-v1` test sets. MMev follows Kev's all-source test protocol and excludes both records with the reused CodeReviewer ID. These suites are separate from the 14-dataset `breadth-v1` index.
- [VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench/tree/5937b606df041484205b4c8dc8373e283fc2b645) tests images and videos, preserving question groups and target distributions.
- [ESC-10](https://github.com/karolpiczak/ESC-50) uses all 80 recordings from fold 1 in a zero-shot, ten-class sound identification task.

With `--limit N`, the runner selects N evenly spaced records in file order, starting at index zero. It keeps every question in each selected record. Accuracy compares the most probable option with the most probable target, including ordinal questions. Brier score sums squared probability errors across options. Lower Brier, log loss and calibration error are better. Sample results describe only those records. They do not measure TypeSafe's [workflow evaluation](https://evals.typesafe.ai/) or the private Decision Index.

### Measured Results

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

**The default head is overconfident on hard questions.** On JevBench Hard it got 41 answers right. Kev-0.8B got 40 right with a much lower Brier score of 0.716. The one-question accuracy difference gives little reason to favor MMev. On ESC-10, uniform guessing would average 10% accuracy. The supervised ESC-10 specialist above uses different data and a separate fold.

### Published Reference Results

| Public selection | Kev-0.8B | Kev-4B | Jev 1.13.0 |
| --- | ---: | ---: | ---: |
| JevBench Original | 81.9% | 93.1% | 98.6% |
| JevBench Hard | 36.0% | 54.1% | — |
| Kev developer tooling | 63.7% | 75.6% | — |
| Kev Hard | 66.5% | 80.3% | — |

The JevBench public files match the dataset hashes in Kev's [0.8B](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jevbench-public/kev-08b-r15) and [4B](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jevbench-public/kev-4b-r10) reports. The [JevBench v1 results](https://github.com/fstandhartinger/jevbench/blob/609a664e81f46e03731600bd7bd9f1b7a61257c5/results/jevbench-v1-results.json) report Jev's accuracy on the 72 original public items. Jev's published hard tier includes private items.

The [Kev-0.8B](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/docs/model-cards/kev-0.8b.md) and [Kev-4B](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/docs/model-cards/kev-4b.md) cards report test results for the two Kev suites. Their Jev figures use development splits. Dashes mark cases without a matching published Jev score. The reference systems had different training and inference conditions. These numbers describe the systems as evaluated and cannot isolate the effect of architecture.

## Research Credits

- [Li and Roth’s TREC question classes](https://cogcomp.seas.upenn.edu/Data/QA/QC/) and [Socher et al.’s Stanford Sentiment Treebank](https://aclanthology.org/D13-1170/) supply the labels for the [v4 document study](results/flagship-v4/README.md). We render training sentences as PDFs and compare three feature choices. [Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) describe temperature scaling, which we use to adjust confidence on separate development examples.
- [Research on option order](https://aclanthology.org/2024.findings-naacl.130/) motivated testing reversed presentation alongside direct decisions. [AQuA-RAT](https://aclanthology.org/P17-1015/), [LogiQA](https://ijcai.org/Proceedings/2020/501) and [ARC-Challenge](https://arxiv.org/abs/1803.05457) provide [the independent reasoning questions](benchmarks/reasoning_panel.py). The review method and its weights are MMev experiments.

- [Zhang et al., Tip-Adapter](https://arxiv.org/abs/2207.09519) motivated adding visual evidence to pretrained scores. [MMev’s visual probes](mmev/vision.py) fit ridge classifiers on pooled Gemma features and save their weights. They store no training images or per-example embedding cache.
- [Piczak’s ESC-50](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) supplied the separate frog, bird and cricket evaluation. [Recording credits and terms](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) apply. The [UK Debt Management Office](https://www.dmo.gov.uk/publications/) supplied the second set of auction layouts. The [PDF comparison](mmev/numeric.py) uses a bounded parser and decimal arithmetic.
- [Benchmark Heaven](https://github.com/fstandhartinger/jevbench), [Kev](https://github.com/jaredpalmer/kev) and [Decagon](https://huggingface.co/decagon-ai/Decibel-30B-A3B-v0) provide the [public text evaluation and matched references](results/competitors/README.md).

- [Wortsman et al., WiSE-FT](https://arxiv.org/abs/2109.01903) motivated comparing the original and fitted projections under distribution shift. MMev varies their contribution using similarity to training features and validation results by input type. [The Gemma 4 technical report](https://arxiv.org/abs/2607.02770) describes the backbone. We select intermediate audio representations with group-held-out validation, extending the exit idea in [DeeBERT](https://aclanthology.org/2020.acl-main.204/) to fixed audio questions.
- [TreasuryDirect](https://www.treasurydirect.gov/TA_WS/securities/auctioned?format=json) supplied the real document audit and structured labels. The [audio audit](benchmarks/release_audio.py) lists individual iNaturalist recording credits. [Prior audio test](benchmarks/wildlife_test.json) and [prior audio holdout](benchmarks/wildlife_holdout.json) recordings are development data for the v2 wildlife classifier.

- [iNaturalist](https://registry.opendata.aws/inaturalist-open-data/), [Wikimedia Commons](https://commons.wikimedia.org/), [arXiv](https://arxiv.org/), and the [USGS earthquake catalog](https://earthquake.usgs.gov/fdsnws/event/1/) supply the recent observations, videos, papers and event readings. The [multimodal report](results/zero-shot/README.md#sources-and-selection) credits the older CIFAR-10, FSDD and UCF101 test sources and links each selection rule. See [sample credits](mmev/playground/samples/credits.txt) for the packaged examples.

- [Gao et al., PAL](https://proceedings.mlr.press/v202/gao23f.html) inspired splitting language interpretation from computation. For policy decisions, Qwen proposes one conditional expression. [MMev](mmev/policy.py) checks the fields, operations and outcome names, then computes the answer with a restricted interpreter.
- [Kev’s evaluation suites](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals) supply the transfer-v4, decision-v2 and devtools-v1 examples. We use its adaptation of [NVIDIA When2Call](https://huggingface.co/datasets/nvidia/When2Call) to test when an assistant should use a tool or request more information.
- [Wu et al., TinyCLIP](https://arxiv.org/abs/2309.12314) supplies the compact vision and text encoders. We [export the two towers](benchmarks/export_media.py) and compare descriptions with pooled visual features from photos, rendered pages and video frames.
- [Google’s YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) supplies the audio embeddings through [mydubber-org’s ONNX conversion](https://huggingface.co/mydubber-org/yamnet-onnx/tree/fc1697c7001385c7aead5a7411cf0474a4812a5d). We fit the browser readout on ESC-10 folds 1–4.
- [Pasad, Shi and Livescu](https://arxiv.org/abs/2211.03929) studied how speech representations vary by layer. MMev [compares each audio layer](mmev/audio_depth.py) by grouped classification accuracy. We fit on the [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) and tested on [Becker et al., AudioMNIST](https://www.sciencedirect.com/science/article/pii/S0016003223007536).
- [Google Research’s Hoplite taxonomy](https://github.com/google-research/perch-hoplite/tree/75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e/perch_hoplite/taxonomy) maps species to animal classes. We use this map to [compare nine relative species scores with 1,536 embedding features](results/wildlife/README.md).
- [Van Merriënboer et al., Perch 2.0](https://arxiv.org/abs/2508.04665) provides wildlife embeddings through [Calotriton’s hosted ONNX conversion](https://huggingface.co/Calotriton/perch-v2-onnx/tree/bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480). See the [iNaturalist recording credits](benchmarks/wildlife_confirm.json) and [evaluation protocol](results/audio-transfer/README.md#protocol).
- The [Google Decisions media table](https://aistudio.google.com/docs/decisions-api#media) informed the file format tests. The **Model Licenses** link in the [compact playground](#compact-playground) and the bundled `media/credits.txt` cover the weights, sample files, PDF.js, HEIC decoder, FFmpeg and runtime licenses.
- [Xin et al., DeeBERT](https://aclanthology.org/2020.acl-main.204/) inspired intermediate exits. [Our implementation](mmev/text.py) selects one exit per task using validation accuracy and loads just that prefix. DeeBERT uses input-dependent exits.
- [Xiao et al., C-Pack](https://arxiv.org/abs/2309.07597) describes the BGE family. We use [BGE Small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a), average the non-padding token states and fit supervised ridge classifiers. [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) runs the exported stages in the local compact playground.
- [Li and Roth, Learning Question Classifiers](https://aclanthology.org/C02-1150/) supplies the TREC task. [Zhang, Zhao and LeCun](https://arxiv.org/abs/1509.01626) introduced the AG News and DBpedia benchmark splits used in our [text evaluation](benchmarks/text_depth.py).


The measurements in this repository come from MMev runs. The following work informed the methods and comparisons.

| Research | What MMev uses | Where to look |
| --- | --- | --- |
| [Turian et al., HEAR](https://proceedings.mlr.press/v176/turian22a.html) | Evaluate a frozen audio representation with a separately trained classifier. Our experiment uses ESC-10 and a Gemma encoder, with a different evaluation protocol from the HEAR challenge. | [Sound experiment](benchmarks/esc10.py) |
| [Okabe, Koshinaka & Shinoda, Attentive Statistics Pooling](https://arxiv.org/abs/1803.10963) | We concatenate the temporal mean and standard deviation of valid frames. This is the uniform statistics-pooling baseline discussed in the paper. We omit its learned attention weights. | [Audio pooling](mmev/audio.py) |
| [Wang et al., SimpleShot](https://arxiv.org/abs/1911.04623) and [Snell et al., Prototypical Networks](https://arxiv.org/abs/1703.05175) | Centering, L2 normalization and class prototypes informed the development comparisons. The released head adds training-set standardization and uses ridge regression for classification. | [Development comparisons](results/v0.3.0/README.md) |
| [Bertinetto et al., Meta-learning with differentiable closed-form solvers](https://arxiv.org/abs/1805.08136) | The small-sample solver uses the dual form of ridge regression. MMev chooses the smaller linear system, freezes the encoder and fits a single task without meta-training. | [Ridge solver](mmev/specialist.py) |
| [Majumdar & Ginsburg, MatchboxNet, §5.1](https://www.isca-archive.org/interspeech_2020/majumdar20_interspeech.pdf#page=3) | Randomizing the signal-to-noise ratio during augmentation inspired the second classifier. We use synthetic Gaussian noise at 5–25 dB, keep the original examples and refit only the readout. The pink-noise test is our own control. | [Augmentation](mmev/audio.py) and [stress tests](benchmarks/audio_stress.py) |
| [Guo et al., On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599) | One scalar temperature fitted by minimizing negative log likelihood. The released audio head uses out-of-fold training scores. The general decision head uses a separate calibration set. | [Calibration](mmev/training.py) |
| [Zheng et al., Large Language Models Are Not Robust Multiple Choice Selectors](https://arxiv.org/abs/2309.03882), [Pezeshkpour & Hruschka, option order sensitivity](https://aclanthology.org/2024.findings-naacl.130/) and [Atabuzzaman et al., selection bias in vision-language models](https://arxiv.org/abs/2509.16805) | These studies motivated changing option positions while holding evidence and answer meanings fixed. MMev reports how often the winner changes. We do not implement PriDe. | [Choice-order experiment](benchmarks/choice_order.py) |
| [Yuan & Yuan, Rotation Is Not Enough](https://arxiv.org/abs/2611.40896) | We implement the cyclic baseline discussed in the paper. Every option visits every letter position, then we realign probabilities by key and average them. Circular precedence remains fixed, so the test cannot detect every order effect. | [Order averaging](mmev/ordering.py) |
| [Koehn, Statistical Significance Tests for Machine Translation Evaluation](https://aclanthology.org/W04-3250/) and [Loy & Korobova, Bootstrapping Clustered Data in R](https://journal.r-project.org/articles/RJ-2023-015/) | We estimate paired accuracy differences by resampling whole source recordings or images, retaining all questions within a group. MMev uses a NumPy percentile bootstrap. | [Audio comparison](benchmarks/esc10.py) and [image comparison](benchmarks/choice_order.py) |

[Karol J. Piczak's ESC dataset](https://github.com/karolpiczak/ESC-50) supplies the recordings and source-grouped folds. The [ESC-10 subset](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) carries CC BY 3.0 terms. The [VisualDecisionBench authors](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench) supply images, questions and target distributions. [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it) supplies the frozen backbone. The compact readout, packed scoring implementation and release measurements are specific to this project.

The playground uses [Space Grotesk](mmev/playground/fonts/space-grotesk-LICENSE.txt) and [IBM Plex Mono](mmev/playground/fonts/plex-mono-LICENSE.txt) under the SIL Open Font License. Both fonts are served locally.

## License

[Apache 2.0](LICENSE) covers the MMev code. Model weights and benchmark data are downloaded separately under their respective terms.
