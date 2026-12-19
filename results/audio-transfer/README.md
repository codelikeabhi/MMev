# Does audio accuracy hold up on new recordings?

**Spoken digits transferred well. Wildlife sounds remain difficult.** We trained small classifiers on frozen audio features and evaluated 780 other recordings on 19 December 2026. We used the same files and answer labels for every method within each task.

![Accuracy with grouped 95% bootstrap intervals and exact counts for both panels](accuracy.svg)

[Metrics, per-class counts and paired changes](report.json) · [Blind replay counts](replay.json) · [Evaluation code](../../benchmarks/audio_transfer.py) · [Run locally](#reproduce)

## Confirmation results

| Method | Wildlife · first | Wildlife · confirmation | Digits · first | Digits · confirmation |
| --- | ---: | ---: | ---: | ---: |
| Gemma direct | 30/90 | 30/90 | 97/200 | 195/400 |
| Gemma option averaging | 30/90 | 30/90 | 148/200 | 278/400 |
| Gemma 3 audio layers | 42/90 | 35/90 | 200/200 | 400/400 |
| Gemma 12 audio layers | 44/90 | 41/90 | 200/200 | 400/400 |
| Gemma selected depth | 40/90 | 40/90 | **200/200** | **400/400** |
| YAMNet | 47/90 | 38/90 | — | — |
| Perch 2.0 | **68/90** | **47/90** | — | — |

The general Gemma 4 E2B IT model used the original questions and zero task labels for fitting. Averaging gives every choice every possible letter position. All other rows use **supervised, fixed-question classifiers**. Each one uses only the labeled development set for its task. The ONNX encoders were tested on wildlife only. No competitor ran on these panels.

### Spoken digits

MMev trained on 300 [FSDD](https://github.com/Jakobovski/free-spoken-digit-dataset) recordings and tested on a different corpus, [AudioMNIST](https://github.com/soerenab/AudioMNIST/tree/630d7dab4c040882834de6fa21baf9a60372accd). All three trained depths scored 600/600 across the 60 speakers. That is **one hash-selected recording of each digit per speaker**, a small subset of AudioMNIST. The pretrained model’s exposure to either public dataset is unknown.

- On the 400 confirmation clips, the selected classifier fixed 205 direct errors, introducing none. The paired gain was **51.25 percentage points** with a 95% speaker bootstrap interval of +47.0 to +55.75 points. Against averaging, it fixed 122 errors and introduced none.
- Layer five won on development, running 5 of 12 audio blocks and skipping the language model. Its confirmation Brier loss was 0.000028, compared with 0.001449 at three layers and 0.000434 at twelve. The three-layer classifier matched its accuracy with less computation.
- All speakers had every digit correct. Resampling these speakers gives a zero-width interval at 100%. It cannot tell us the error rate on future speakers, microphones, noisy environments or continuous speech.

### Wildlife

The general model predicted “Bird” for all 180 clips. The two-layer Gemma classifier recovered some insect and amphibian calls, but its 40/90 on the confirmation panel was below the full audio encoder’s 41/90. We tried YAMNet and Perch **after seeing the first wildlife results**, then used 90 new observers to test whether the improvement held.

Perch scored **52.2% on confirmation**, down from 75.6% on the first panel. Against direct prediction it fixed 27 errors and broke ten, a gain of 18.9 points (paired 95% interval +6.7 to +31.1). Its gain over the selected Gemma classifier was inconclusive (−4.4 to +18.9 points).

| Perch on confirmation | Correct | Errors |
| --- | ---: | ---: |
| Birds | 20/30 | 10 |
| Insects | 16/30 | 14 |
| Amphibians | 11/30 | 19 |

At a 90% confidence threshold, Perch accepted 37 of the 90 recordings and got eight of those wrong. One observation labeled as a bird received 99.4% for amphibian. Treat confidence as a model output. The community identification covers an observation, and the first five seconds can contain background calls or omit the target animal.

### Does listening longer help?

**Exploratory follow-up.** We revisited both sets after inspecting the errors. We kept the same Perch classifier, extended each clip to the first 30 seconds or the end of the recording and verified that the first five seconds were unchanged. The classifier averages embeddings from evenly spaced five-second windows that cover the excerpt.

| Same recordings | First 5 s | Up to 30 s | Fixed / broken | Paired gain, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| First panel | 68/90 | 69/90 | 7 / 6 | +1.1 points (−6.7 to +8.9) |
| Confirmation panel | 47/90 | 54/90 | 10 / 3 | +7.8 points (0.0 to +15.6) |

Each panel required 341 encoder windows, up from 90. Both intervals include zero. A fresh set of observers would be needed to confirm an accuracy gain from listening longer. [Window counts, errors and confidence](windows.json) · [Paired evaluation](../../benchmarks/audio_windows.py)

## Protocol

1. **Freeze development data.** The 42 recordings in our [earlier zero-shot evaluation](../zero-shot/README.md) became wildlife development data. The first five seconds are 16 kHz mono. We used seven folds with two recordings per group of animals per fold. FSDD used training repetitions 5, 15, 25, 35 and 45 per speaker and digit, holding out one speaker at a time. Each training split includes every label.
2. **Select on development only.** We ran the frozen Gemma audio tower once per clip and pooled each layer’s valid frame means and standard deviations. Within each fold, we fitted the center, scale and ridge readout on the other folds. The highest number of correct out-of-fold predictions selected a depth, breaking ties in favor of fewer blocks. Temperature was fitted to out-of-fold logits. The deployed classifier was refitted on all development clips. Selection and calibration share development data, so their reported numbers are exploratory.
3. **Use the same readout for other sound encoders.** YAMNet uses frame means and standard deviations. Perch uses its 1,536-dimensional embedding. We upsampled the same 16 kHz clips to 32 kHz, removed the mean and scaled the peak to 0.25. All classifiers use the same [ridge solver](../../mmev/specialist.py) and out-of-fold temperature procedure. No pretrained species labels enter the decision.
4. **Keep both test panels separate.** We chose the additional speakers after the first digit panel scored perfectly. We retained the same sampling rule and frozen weights. The wildlife confirmation set uses a different license pool and collection dates. We verified the saved heads against independent fits, checked for repeated decoded audio, and kept the first and confirmation panels separate in all comparisons.
5. **Replay without benchmark prompts or labels.** [The replay](../../benchmarks/audio_replay.py) reads files sorted by opaque digest and calls the saved classifier with just one audio block. It joins the labels afterward. All four counts reproduced. Permuting labels with seed 2026 gave 20/200 and 46/400 for digits, and 42/90 and 27/90 for wildlife. This checks scoring and order dependence. It cannot rule out pretraining exposure.
6. **Estimate uncertainty.** Each paired interval uses 10,000 group bootstrap samples with seed 2026. We resample whole speakers for digits and observers for wildlife. The [report](report.json) includes predicted label counts, calibration, Brier loss, log loss, per-class correct counts and all paired differences against the selected classifier. Intervals are descriptive, without adjustment for multiple comparisons.

| Development task | Correct by audio layer, 1 through 12 | Selected |
| --- | --- | ---: |
| Wildlife · 42 clips | 31, 33, 32, 30, 27, 22, 22, 20, 23, 20, 19, 24 | 2 |
| Digits · 300 clips | 249, 280, 291, 293, 297, 294, 295, 295, 295, 295, 296, 295 | 5 |

## Data and research credits

- [iNaturalist](https://api.inaturalist.org/v1/docs/) supplied research-grade, sound-only observations. We verified all 222 observers, observation IDs, original files and decoded excerpts were distinct. Observation dates are contributor-reported. The [42 development recordings](../../benchmarks/fresh_sounds.py) date from May 1 to July 10, 2026. The [first 90](../../benchmarks/wildlife_test.json) date from July 27 to November 27. Both use CC0 recordings. The [confirmation manifest with recording credits and source links](../../benchmarks/wildlife_confirm.json) covers 90 CC BY recordings from October 6 to December 18. The [first panel](../../benchmarks/wildlife_test.py) and [confirmation](../../benchmarks/wildlife_confirm.py) builders verify original and decoded checksums.
- [Jakobovski et al., Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1) supplies [training clips](../../benchmarks/fresh_motion.py). [Becker et al., AudioMNIST](https://www.sciencedirect.com/science/article/pii/S0016003223007536) supplies the [600 test clips](../../benchmarks/spoken_test.py). We started with speaker 02 and took every third speaker, then tested all remaining speakers. We hashed speaker and digit to pick one of 50 repetitions.
- [Pasad, Shi and Livescu](https://arxiv.org/abs/2211.03929) studied how representation quality varies across speech layers. Our [audio selection procedure](../../mmev/audio_depth.py) uses grouped classification accuracy at each layer. We use the [Gemma 4 E2B IT weights](../zero-shot/README.md#what-counts-as-new) and [statistical pooling and calibration](../../README.md#research-credits) described in the main README.
- [Van Merriënboer et al., Perch 2.0](https://arxiv.org/abs/2508.04665) supplies the bioacoustic representation via [Justin Chu’s ONNX conversion hosted by Calotriton](https://huggingface.co/Calotriton/perch-v2-onnx/tree/bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480). [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet) supplies general sound features via [mydubber-org](https://huggingface.co/mydubber-org/yamnet-onnx/tree/fc1697c7001385c7aead5a7411cf0474a4812a5d). MMev verifies [pinned model digests](../../mmev/sound_models.py).

## Reproduce

Use a source checkout. The following command fits the classifiers and skips both test downloads.

```sh
python -m pip install -e '.[audio,serve]' av==19.1.0
python benchmarks/audio_transfer.py --fit-only --heads runs/audio --out runs/audio/training.json
mmev serve --audio-head runs/audio/perch.safetensors
```

Choose one recording at [localhost](http://127.0.0.1:8009/). Replace the head with `digits.safetensors` for spoken digits, `wildlife.safetensors` for two-layer Gemma, or `yamnet.safetensors` for YAMNet. Each head expects a single audio clip and its own fixed question. Inputs outside the label set still receive an answer.

For the full evaluation and independent replay, use a fresh output folder.

```sh
python benchmarks/audio_transfer.py --heads runs/recheck --out runs/recheck/report.json
python benchmarks/audio_replay.py --heads runs/recheck --out runs/recheck/replay.json
python benchmarks/audio_windows.py --head runs/recheck/perch.safetensors --out runs/recheck/windows.json
python benchmarks/audio_chart.py
```

The chart command rebuilds the published SVG from the checked-in report. Use `--tasks digits` or `--tasks wildlife` on the transfer script for one task. The complete benchmark downloads Gemma (about 10.3 GB), Perch (409 MB), YAMNet (16 MB) and the source recordings. Use `--model-path`, `--perch-path` and `--yamnet-path` for local model directories. The benchmark cache defaults to `.cache/audio-transfer`. The runs used Apple MPS for Gemma, ONNX Runtime 1.32.0 on CPU for Perch and YAMNet, Python 3.13, PyTorch 2.16.0, Transformers 5.27.1 and PyAV 19.1.0. Numerical results and audio decoding can vary with the platform. Source files and model weights stay local.
