# How well does MMev handle new files?

We ran **862 decisions** through two methods each on 19 December 2026. There are 502 decisions on recent inputs, 260 on older test subsets and 100 in a separate follow-up. Several rows use different views of the same material. Combining them into one accuracy would give extra weight to repeated events and papers.

![Per-source accuracy, uniform guessing and grouped 95% bootstrap intervals, followed by a separate two-file test](accuracy.svg)

[All source metrics](report.json) · [October comparison](october.json) · [Evaluation code](../../benchmarks/zero_shot.py) · [Try the files locally](../../README.md#run-locally)

## What counts as new?

We used the default MMev decision head on frozen Gemma 4 E2B IT. We did no training, few-shot prompting, calibration or threshold selection on these examples. Inputs were decoded locally. Only the input blocks, instructions and answer options reached the scorer. The loader removed gold labels, file paths, source IDs and grouping metadata before prediction.

[Google released Gemma 4 on April 2, 2026](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/). We checked the local model.safetensors file against both the [April release](https://huggingface.co/google/gemma-4-E2B-it/tree/4742fe843cc01b9aed62122f6e0ddd13ea48b3d3) and the [November 3 revision used here](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37). All three have SHA-256 `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550`. The tokenizer and chat template come from November.

The recent panel uses event, submission or contributor-reported recording dates after the weights were published. USGS events offer the strongest time boundary. Photos and clips could be misdated, and earlier copies of papers may exist. We cannot audit the base model’s training corpus. Older public datasets have unknown exposure. These are first evaluations on fixed selections. Future changes informed by these results need a fresh test.

## A file comparison that changed the result

In September, the model got **85/100** pairs right when both latitudes were in one JSON file. When we plotted the first value and kept the second in JSON, the model answered “Same” every time. That change fixed 12 errors and introduced 47.

We then asked a narrower question of each file separately. Which hemisphere is the event in? The model chooses between North and South. [MMev compares](../../mmev/comparison.py) the two probability distributions by summing the products for matching labels. For example, north probabilities of 0.9 and 0.2 give an overlap of 0.26. The decision is “Different” at or below 0.5. Overlap describes independent draws from the two outputs. It does not guarantee that either reading is correct.

We evaluated this change on **October events with no September IDs**. Both approaches received the same chart and JSON for each pair.

| October 2026 · USGS | Passes per pair | Correct | Predicted same | Predicted different | Brier score ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ask jointly | 1 | 50/100 | 100 | 0 | 0.70341 |
| Read each hemisphere, then compare | 2 | **100/100** | 50 | 50 | 0.000004 |

The second method changes both the prompt and computation. Each chart includes a printed number, so the result tests sign matching and does not establish graph-reading ability in general. A program can compare raw numeric fields directly. The experiment asks how to compare evidence when one field is presented as pixels.

Each of 25 groups contains two possible first events and two possible second events, with one north and one south on either side. We tested all four pairings. Every file occurs twice with opposite labels. A predictor that ignores either side can get only half right. Each group showed the same 50-point gain, so the empirical bootstrap interval collapses to a point. This provides little information about new types of charts or tasks.

**Try it.** Run `mmev serve`, open [the playground](http://127.0.0.1:8009/), select **File match** and click **Compare a field → Run check**. Return to **Answers**, select **Switch record** and repeat. The chart stays fixed. The two JSON records come from the first October group and were packaged after scoring.

## Results by source

Direct uses a single canonical choice order. Averaged rotates every choice through every position and averages probabilities after aligning labels. It uses extra question branches. Each method runs on all examples in a row. Fixed and broken count changes from direct to averaged. Intervals are in percentage points.

| Input | Choices | Groups | Direct | Averaged | Fixed / broken | 95% interval for change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| iNaturalist photos | 6 | 60 | 52/60 | 53/60 | 1 / 0 | 0 to +5 |
| iNaturalist sounds | 3 | 42 | 14/42 | 14/42 | 0 / 0 | 0 to 0 |
| Commons silent clips | 2 | 20 | 19/20 | 19/20 | 0 / 0 | 0 to 0 |
| arXiv first page as image-only PDF | 4 | 40 | 30/40 | 27/40 | 1 / 4 | −17.5 to +2.5 |
| arXiv first page as text | 4 | 40 | 33/40 | 35/40 | 3 / 1 | −5 to +15 |
| September USGS CSV | 2 | 25 | 79/100 | 50/100 | 15 / 44 | −35 to −23 |
| September USGS JSON | 2 | 25 | 85/100 | 50/100 | 3 / 38 | −40 to −30 |
| September USGS chart + JSON | 2 | 25 | 50/100 | 50/100 | 50 / 50 | 0 to 0 |
| CIFAR-10 test | 10 | 100 | 94/100 | 92/100 | 1 / 3 | −6 to +2 |
| FSDD test | 10 | 6 | 26/120 | 44/120 | 28 / 10 | +5 to +25 |
| UCF101 subset test | 10 | 29 | 32/40 | 35/40 | 3 / 0 | 0 to +19 |

**Audio is the main weakness.** Both methods predicted “Bird” on all 42 wildlife recordings. Direct predicted “8” on 106 of 120 spoken digits. Averaging helped on digits and hurt on structured records. Even identical accuracies can conceal a complete reversal. On the September mixed inputs, averaging changed all 100 answers to “Different”.

**Paired format changes.** Using the same direct scorer, extracting text from the 40 pages fixed eight errors and introduced five compared with page images. The paired interval was −10 to +25 points. Changing CSV to JSON fixed 14 and broke eight (−2 to +14 points). Neither establishes a reliable advantage. Switching from JSON to chart plus JSON reduced accuracy by 35 points (−40 to −30).

For each row we resample whole groups with replacement 10,000 times, keeping both predictions paired, seed 2026. Groups are individual items, speakers for FSDD, source video groups for UCF101 and the four-pair groups for USGS. These percentile intervals describe variability in the selected groups. They cannot capture selection bias or uncertainty from unobserved groups. Six speakers and twenty curated clips make particularly small samples. We make no multiple-comparison or population-wide superiority claim.

The [report](report.json) includes top-choice accuracy, predicted label counts, summed multiclass Brier loss, negative log likelihood in nats, ten-bin expected calibration error, paired changes and manifest digests. Ties use the first canonical key. No matched Kev, Jev or Google Decisions predictions were collected here. [Kev’s text suites](../transfer-v4/README.md) have a different split, model and scoring protocol.

## Sources and selection

- **Photographs.** iNaturalist Licensed Observation Images was accessed on 19 December 2026 from [the AWS Open Data Registry](https://registry.opendata.aws/inaturalist-open-data/). We used 60 CC0 photos with research-grade observations from October 1–4, ten per group across birds, mammals, reptiles, insects, fungi and plants. Each observer and species appears once. [Selection, IDs and checksums](../../benchmarks/fresh_recent.py)
- **Wildlife audio.** We used [iNaturalist](https://api.inaturalist.org/v1/docs/) observations from May 1 to July 10, one per observer, with 14 CC0 recordings each for birds, insects and amphibians. The first five seconds or less were converted to 16 kHz mono. The community label identifies the subject of the recording. The animal may be quiet or absent from the excerpt. [Recording manifest](../../benchmarks/fresh_sounds.py)
- **Video.** Twenty [Wikimedia Commons recordings](https://commons.wikimedia.org/?curid=191005866) dated April 24 to October 28 were screened for visible birds or rail transport, ten per class. We used two silent seconds at eight frames per second. MMev samples frames at half-second intervals. This task measures recognition of two distinct scenes. [Page IDs, dates, license per recording and checksums](../../benchmarks/fresh_clips.py)
- **Documents.** We used ten primary submissions per category from the August 2026 arXiv listings for [language](https://arxiv.org/list/cs.CL/2026-08?show=50), [vision](https://arxiv.org/list/cs.CV/2026-08?show=50), [robotics](https://arxiv.org/list/cs.RO/2026-08?show=50) and [sound](https://arxiv.org/list/cs.SD/2026-08?show=50). We verified the v1 dates (May 29 to August 3) and categories against the stamp, then cropped it out. Each cropped page became a raster-only PDF and a text file. The first ten eligible papers per subject met file size, verifiable stamp and extractable text criteria. [Paper IDs and filtering](../../benchmarks/fresh_documents.py)
- **Structured and mixed inputs.** [USGS earthquake catalog](https://earthquake.usgs.gov/fdsnws/event/1/) worldwide events of magnitude 5 or higher. We sorted 165 September and 224 October records by SHA-256 of their event IDs and took the first 50 positive and 50 negative latitudes each month. We kept [September](../../benchmarks/usgs-2026-09.csv) and [October](../../benchmarks/usgs-2026-10.csv) IDs, timestamps and latitudes for reproducibility. MMev generated the [pairings and charts](../../benchmarks/fresh_events.py) from those readings.
- **Older subsets.** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Krizhevsky, Nair and Hinton supplies ten test images per class selected by [fixed hash order](../../benchmarks/fresh_vision.py). [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset) supplies official test repetitions 0 and 4 for each speaker and digit. [UCF101](https://www.crcv.ucf.edu/data/UCF101.php) by Soomro, Zamir and Shah supplies four silent excerpts per action from the test partition of [Sayak Paul’s ten-class subset](https://huggingface.co/datasets/sayakpaul/ucf101-subset). [Sampling code](../../benchmarks/fresh_motion.py)

## Reproduce

From a source checkout with Python 3.13, run the following commands. Only the last command is needed to regenerate the figure from the published JSON.

```sh
python -m pip install -e . pyarrow imageio-ffmpeg
python benchmarks/zero_shot.py --out runs/zero-shot/report.json
python benchmarks/cross_file.py --out runs/zero-shot/october.json
python benchmarks/zero_shot_chart.py --dir runs/zero-shot
python benchmarks/zero_shot_chart.py
```

The first two evaluations load the default model. Use `--model-path /path/to/checkpoint` with a local copy of the pinned revision. The first script accepts `--panels recent sounds clips documents events vision motion` or any subset. Use `--report-only` to aggregate existing predictions. The chart requires both full reports. Run `python benchmarks/fresh_events.py` to verify the selected events against the live catalogs. Later revisions may change their digests.

Downloads, derived media, labels and per-item predictions stay under `.cache/zero-shot` by default. The downloaders check digests and fail on missing or changed sources. Preserve the cache to rerun later. Observe each source’s terms. We used Apple MPS, PyTorch 2.16.0, Transformers 5.27.1, PyAV 19.1.0, Pillow 13.0.0, pypdfium2 5.15.2, PyArrow 26.0.1 and imageio-ffmpeg 0.8.2. Decoding and numerical differences can affect results.
