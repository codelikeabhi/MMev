# MMev 0.3.0 experiments and model card

[Release files](https://github.com/codelikeabhi/MMev/releases/tag/v0.3.0) · [Research credits](../../README.md#research-credits) · [ESC-10 metrics](esc10.json) · [Stress tests](audio-stress.json) · [Timing](audio-timing.json) · [Image metrics](visual-image.json)

## Which part of Gemma can recognize a sound?

We tested whether the model's early audio features contain enough information to classify environmental sounds even when the language model chooses the wrong label. We found that a **supervised readout on three frozen audio blocks** was competitive with a readout on the full audio tower on this small test.

| Classifier | Labeled training clips | Correct on fold 5 | Brier ↓ | Ten-bin calibration error ↓ |
| --- | ---: | ---: | ---: | ---: |
| Gemma 4 E2B IT with the original letter head | 0 | 8/80 | 1.045 | 0.257 |
| Spectrogram statistics + ridge | 320 | 62/80 | 0.364 | 0.128 |
| Full 12-block audio tower with projection + ridge | 320 | 77/80 | 0.082 | 0.053 |
| First three blocks + ridge | 320 | **78/80** | **0.060** | **0.045** |
| First three blocks with shuffled training labels | 320 | 6/80 | — | — |

The zero-shot and supervised systems receive different information. The comparison with the other two supervised models isolates feature choice more directly. The three-block model gained 20 percentage points over the spectrogram baseline, with a paired 95% bootstrap interval of +9.7 to +29.8 points. Its one-answer lead over the full tower is inconclusive (0.0 to +4.2 points). The practical result is a smaller encoder. We retained 76,627,616 of the full audio encoder's 304,824,608 parameters and skipped the language model and vision encoder. All 400 pooled feature vectors matched the corresponding layer in the full model exactly on this machine.

### Data and method

- [ESC-10](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) has 400 five-second clips, 40 per class. The runner checks the metadata, a digest over all files and that every original recording occurs in one fold. There were 304 source recordings, 57 in the test split. We cannot rule out overlap with Gemma's pretraining data.
- Development used folds 1–4. We compared pooling, normalization, prototypes, ridge penalties and encoder depths by leaving each development fold out in turn. A centered cosine prototype classifier at block 3 got 278/320. The selected standardized linear ridge model got 305/320. Block 6 reached 306/320. We chose block 3 for lower compute before opening fold 5. These development scores include model selection.
- We decode to 16 kHz mono and use Gemma's feature extractor. We concatenate the temporal mean and population standard deviation over valid frames into 2,048 values. Each fit standardizes columns with training statistics, normalizes examples to unit length and solves one-hot ridge regression with penalty 0.1. The head stores the column means, scales and regression weights. We fit a single temperature on out-of-fold training scores, then refit the weights on all development data.
- Fold 5 has eight examples per class. The original specialist missed one chainsaw and one crackling fire. At a 0.90 threshold it accepted 68, including both mistakes. Thresholds are descriptive. No future error bound follows from these results.
- We use 10,000 paired bootstrap samples with seed 42, resampling whole source recordings for audio and whole image hashes for vision. Each sample preserves all items in a group. The intervals quantify evaluation-sample variation for these fitted models. They exclude training variation and model selection.

### Stress tests and the experimental head

We added this experiment **after observing the clean head fail under white noise**. We kept fold 5 out of fitting. The comparisons below are exploratory because we reused those test clips. The augmented fit adds one Gaussian-noise copy per training recording at a random 5–25 dB signal-to-noise ratio, seed 2026. Each copy stays with its original fold during calibration. The 640 training rows still represent 320 clips.

| Test condition | Original correct | Augmented correct | Original errors / accepted | Augmented errors / accepted |
| --- | ---: | ---: | ---: | ---: |
| Unmodified | 78/80 | 75/80 | 2/68 | 3/71 |
| Gain reduced by 12 dB | 79/80 | 77/80 | 1/67 | 1/66 |
| White noise at 10 dB SNR | 40/80 | 72/80 | 25/51 | 0/64 |
| Pink noise at 10 dB SNR | 56/80 | 73/80 | 7/42 | 2/67 |

Acceptance uses the same 0.90 cutoff throughout. Both heads see identical perturbations with independent test noise seeds (42 and 999). SNR is set before clipping. Pink noise was absent from augmentation. The experiment covers one draw per clip and condition. It does not establish robustness to real microphones, overlapping events or new environments.

### Intended use and limitations

These are closed-set demonstration classifiers for one dominant sound from ten classes. **They have no unknown class.** Both assigned five seconds of digital silence to dog, with confidence 0.66 and 0.59. Handle silence and out-of-scope audio upstream. Avoid using either classifier for safety-critical alerts. Use the original as the clean-data reference. Evaluate the experimental head on your own noisy data before choosing between them.

Both files require the matching [Gemma checkpoint](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37). Each is 99,072 bytes and contains the fitted head, calibration temperature, task schema and encoder fingerprint. Neither includes recordings or Gemma weights. The fingerprint binds the readout to preprocessing and encoder weights.

| Release asset | SHA-256 |
| --- | --- |
| [Original head](https://github.com/codelikeabhi/MMev/releases/download/v0.3.0/esc10-gemma4-e2b-v1.safetensors) | `7c0c5f6f97249027e9eb9c3e96ad560df9fe398f86d03ff66466ba25c828d130` |
| [Noise-augmented head](https://github.com/codelikeabhi/MMev/releases/download/v0.3.0/esc10-gemma4-e2b-noise-v1.safetensors) | `8a47d83772e26f4443262ea680be9d4338222f5df72b9c51238025fc50eeaf1a` |

### Timing

On one Apple M5 Pro using Metal, the original specialist took 20.0 ms median and 26.9 ms p95 per clip. The zero-shot Gemma path took 130.3 ms median and 300.9 ms p95. We measured one sequential run per configuration over the same 80 clips, including preprocessing and the first inference but excluding downloads and model loading. The accuracy comparison also changes supervision. Hardware, cache state and concurrency affect timing.

## Does every option deserve the first position?

We ran every cyclic rotation of each choice question, kept each option key paired with its description and pooled the probabilities by key. The first branch in the same batch provides the canonical baseline. A branch can use only the evidence and its own question. For soft targets we use the largest target probability to determine accuracy and the whole distribution for Brier and log loss.

| Selection | Canonical correct | Balanced correct | Winner changed across rotations |
| --- | ---: | ---: | ---: |
| JevBench Original, choice questions | 33/36 | 32/36 | 7/36 |
| ESC-10 fold 1, zero-shot | 11/80 | 9/80 | 80/80 |
| VisualDecisionBench image pilot | 67/117 | 77/117 | 58/117 |
| VisualDecisionBench image validation | 649/1,083 | 656/1,083 | 602/1,083 |

The pilot used 128 evenly spaced image records. We chose arithmetic averaging after the pilot and excluded pilot image hashes from validation. Validation included 839 distinct images with choice questions. It used 5,301 question branches and 786,824 packed input tokens. We ran one choice question with its rotations at a time. Binary and rubric questions were outside this test.

The validation accuracy difference was +0.65 percentage points, with a paired 95% bootstrap interval from −1.52 to +2.84. There were 76 fixes and 69 regressions. Brier score decreased from 0.690 to 0.522, negative log likelihood from 2.488 to 1.362, and top-label calibration error from 0.318 to 0.140. The clearer change is in probability quality. Extra branches cost compute, and rotation leaves some ordering effects intact. This mode remains optional.

## Reproduce

Use the [source installation](../../README.md#run-locally) at tag `v0.3.0`. The recorded environment used Python 3.13, PyTorch 2.16.0, Transformers 5.27.1 and NumPy 2.5.5 on Apple Metal. Commands download the pinned model and public data as needed. Supply `--model-path` to use a local checkpoint. Run from the repository root and choose fresh output paths.

```sh
python benchmarks/esc10.py --ablations --output runs/clean.safetensors --augmented-output runs/noise.safetensors
python benchmarks/audio_stress.py --audio-head runs/clean.safetensors
python benchmarks/audio_stress.py --audio-head runs/noise.safetensors
mmev benchmark esc10 --esc-fold 5
mmev benchmark esc10 --esc-fold 5 --audio-head runs/clean.safetensors
python benchmarks/choice_order.py --suite visual-image --split pilot
python benchmarks/choice_order.py --suite visual-image --split validation
python benchmarks/choice_order.py --suite esc10 --split all
python benchmarks/choice_order.py --suite jev-original --split all
```

The recipes report aggregate scores. Retain your own labels, predictions, recordings and model files privately. The checksums above identify the published artifacts. Retraining on different hardware can change floating-point values.

### Attribution

The MMev contributors trained these readouts on [Karol J. Piczak's ESC-10 subset](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE) from [Freesound](https://freesound.org/) recordings, distributed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). The recipe resamples recordings, extracts features and optionally adds noise. For recording identifiers see the [pinned metadata](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/meta/esc50.csv). The [VisualDecisionBench](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench/tree/5937b606df041484205b4c8dc8373e283fc2b645) and [JevBench](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public) authors provide the other evaluations. See [method credits](../../README.md#research-credits) for the academic sources.
