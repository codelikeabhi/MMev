# Which animal is making the sound?

**Grouping species scores raised accuracy from 77.3% to 87.3%** on 150 five-second wildlife clips. Both MMev classifiers used the same frozen Perch 2.0 model, the same 222 labeled training clips and the same 150 new observers. The grouped classifier corrected 21 mistakes and introduced six. Amphibian calls accounted for eight of the 15 additional correct answers.

![Grouped Perch scores versus embeddings on 150 iNaturalist clips. Accuracy increased by 16 points for amphibians, 10 for birds and 4 for insects.](accuracy.svg)

[Full metrics and confusion matrices](report.json) · [Frozen fits](training.json) · [Recording credits](../../benchmarks/wildlife_holdout.json) · [Reproduce](#reproduce)

## What changed

The question was “Which animal group is making the main sound in this wildlife recording?” The choices were **Amphibian**, **Bird** and **Insect**.

The baseline feeds Perch’s 1,536-dimensional embedding to a ridge classifier. The new classifier uses **nine numbers**. We map Perch’s species scores to animal groups using [Google’s Hoplite taxonomy](https://github.com/google-research/perch-hoplite/tree/75fd8a4a3cd4c33c4ccd34ddbf748d8c0027184e/perch_hoplite/taxonomy). Of 14,795 output labels, 1,254 map to amphibians, 10,252 to birds and 2,092 to insects. We skip the other labels.

For each recording, we keep the three highest logits in each group. We average the three group maxima and subtract that average from all nine logits. This preserves the gaps between the strongest calls while removing any common offset. Both classifiers standardize their features, normalize each vector and fit ridge regression with penalty 0.1. Both run the full encoder. The smaller feature vector alone tells us nothing about inference speed.

## Results on the same 150 recordings

| Perch features | Training clips | Correct | Accuracy (95% interval) | Brier | Log loss | ECE | Accepted at ≥90% | Errors accepted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Embedding | 222 | 116 | 77.3% (70.7–84.0) | 0.3113 | 0.5632 | 0.0716 | 27 | 0 |
| **Grouped scores** | **222** | **131** | **87.3% (82.0–92.0)** | **0.2059** | **0.3862** | **0.0484** | **82** | **1** |
| Embedding | 42 | 103 | 68.7% (61.3–76.0) | 0.4659 | 0.8772 | 0.1393 | 68 | 9 |
| Grouped scores | 42 | 127 | 84.7% (78.7–90.0) | 0.2148 | 0.3937 | 0.0563 | 99 | 4 |

Brier loss sums squared probability errors over all three choices and averages across clips. Log loss uses natural logarithms. Expected calibration error (ECE) compares confidence with accuracy in ten equal-width bins. Lower is better for all three. Each class has 50 recordings, so uniform guessing has expected accuracy of 33.3%.

### Paired comparisons

Each row subtracts a baseline from the grouped classifier trained on 222 recordings. The primary comparison holds the training examples fixed. The two smaller controls test how much the number of training examples matters.

| Baseline | Errors fixed | New errors | Accuracy gain in points (95% interval) | Brier change (95% interval) | Exact p |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Embedding · 222** | **21** | **6** | **+10.0 (+3.3 to +16.7)** | **−0.1053 (−0.1701 to −0.0395)** | **0.00592** |
| Embedding · 42 | 37 | 9 | +18.7 (+10.0 to +27.3) | −0.2600 (−0.3671 to −0.1547) | 0.0000406 |
| Grouped scores · 42 | 4 | 0 | +2.7 (+0.7 to +5.3) | −0.0089 (−0.0372 to +0.0191) | 0.125 |

We [resampled observers](../../benchmarks/transfer.py) 10,000 times with seed 2026, keeping each pair together. Intervals use the 2.5th and 97.5th percentiles. The [two-sided exact McNemar test](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) uses a fair binomial split of the discordant pairs. For the primary comparison there were 27 such pairs. We did not adjust for multiple comparisons. With only four discordant pairs against the smaller grouped classifier, the bootstrap interval can overstate certainty. The exact test and the Brier interval leave that improvement uncertain.

### Where the classifier failed

The grouped classifier trained on 222 recordings made 19 errors. Rows below show the community label and columns show the prediction.

| Community label | Amphibian | Bird | Insect |
| --- | ---: | ---: | ---: |
| Amphibian | **45** | 3 | 2 |
| Bird | 2 | **41** | 7 |
| Insect | 5 | 0 | **45** |

At a 90% maximum-probability threshold, 82 of 150 decisions qualified (54.7% coverage). **81 of those 82 were correct.** The only accepted mistake was [a bird observation](https://www.inaturalist.org/observations/404950850) scored 90.7% insect. The embedding baseline accepted 27 and got all 27 right. The threshold simulates sending the remaining clips for review. Confidence can be wrong, particularly when an observation contains overlapping calls.

## How we kept the test separate

1. **Reuse earlier data for development.** All 222 recordings from the [earlier study](../audio-transfer/README.md) became development data, including both earlier test panels. We held out one entire panel at a time in three folds of 42, 90 and 90. The 42-clip controls used seven folds on the original panel. We fitted a scalar temperature on out-of-fold predictions and refitted each ridge classifier on its full training set.
2. **Select features on development.** We tried embeddings, raw scores, the top 1, 2, 3, 5, 10, 20 or 30 scores per group, centered and uncentered variants, and mixtures. Among ties for best development accuracy, Brier loss favored the relative top three. The selected method got 189/222 out of fold versus 160/222 for embeddings. Selection used these scores, so they are exploratory. Even the 42-clip grouped control uses a feature rule chosen with all 222.
3. **Lock the new panel and classifiers.** [Commit 406e8ed](https://github.com/codelikeabhi/MMev/commit/406e8eda33027b019f426c323f2090c78a1e8e29) recorded the holdout, code, taxonomy and classifier fingerprints before test inference. We did no tuning on the 150 recordings. The [builder](../../benchmarks/wildlife_holdout.py) checks all 372 observations for repeated observers, observation IDs, sound IDs, source hashes and decoded waveform hashes.
4. **Run every classifier on the same audio.** We took the first five seconds, decoded at 16 kHz mono, then resampled to 32 kHz, removed the mean and scaled the peak to 0.25 for Perch. The [evaluation](../../benchmarks/wildlife_groups.py) classified audio in filename hash order and joined labels afterward. A separate local HTTP replay shuffled file order and again scored 131/150. Shuffling the reference labels gave 55/150. These checks test ordering and scoring.
5. **Limit the claim.** This is a supervised three-choice wildlife benchmark. All clips receive one of those three answers, even for an unfamiliar sound. The sample is balanced by design and comes from one platform. The observation dates overlap development dates. Observers are disjoint, but sites and species can recur. Contributor dates and community identifications cover whole observations, so the first five seconds can miss the labeled animal. We cannot independently audit every item in Perch’s pretraining data. Kev, Jev and Google Decisions were not evaluated on this panel.

## Sources and credits

- [iNaturalist contributors](https://api.inaturalist.org/v1/docs/) supplied research-grade, sound-only observations. On 19 December 2026, we searched May through September 2026 in descending observation ID order. We took the first 50 eligible recordings per group, processing insects, amphibians and birds in that order. Each first sound had a CC BY credit, was at most 12 MiB and provided five seconds of audio with at least one nonzero sample. Selected observations date from May 3 to September 30. The [holdout manifest](../../benchmarks/wildlife_holdout.json) gives individual credits, source URLs and checksums. Earlier sources include the [original 42](../../benchmarks/fresh_sounds.py), [first 90](../../benchmarks/wildlife_test.json) and [second 90](../../benchmarks/wildlife_confirm.json).
- [Van Merriënboer et al., Perch 2.0](https://arxiv.org/abs/2508.04665) provide the frozen bioacoustic encoder, embeddings and species scores. We used [Calotriton’s pinned ONNX release](https://huggingface.co/Calotriton/perch-v2-onnx/tree/bb0f724ee99fa4e0dc3637d8bbdc6a0e26660480) and Hoplite’s species-to-class mapping. MMev implements the [relative group features](../../mmev/sound_models.py).
- [Bertinetto et al.](https://arxiv.org/abs/1805.08136) informed the [closed-form ridge solver](../../mmev/specialist.py). [Guo et al.](https://arxiv.org/abs/1706.04599) describe the temperature scaling used for [calibration](../../mmev/audio_depth.py).

## Reproduce

Run from a source checkout with a fresh output directory. The first benchmark command fits all four classifiers using only development data. The second checks the saved classifiers and evaluates the holdout. The repository stores manifests and aggregate measurements. The commands download recordings and model weights separately.

```sh
python -m pip install -e '.[audio,serve]' av==19.1.0
python benchmarks/wildlife_groups.py --heads runs/wildlife
python benchmarks/wildlife_groups.py --heads runs/wildlife --out runs/wildlife/report.json
python benchmarks/wildlife_chart.py --report runs/wildlife/report.json --out runs/wildlife/accuracy.svg
mmev serve --audio-head runs/wildlife/grouped222.safetensors --port 8011
```

Open the [local playground](http://127.0.0.1:8011/) and supply a single recording. For a like-for-like comparison, use a five-second clip. For the published figure alone, run `python benchmarks/wildlife_chart.py` with the standard library. Rebuilding the data depends on the source files remaining available and byte-identical.
