# MMev Multimodal E2B v2

On 1,426 new decisions without spoken digits, MMev v2 answered **1,102 correctly (77.3%)**. The original projection scored 1,052 (73.8%) and v1 scored 1,047 (73.4%). All three used the same frozen [Gemma 4 E2B IT](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) features, except that v2 can read intermediate audio layers directly.

![Accuracy by input and model, with repeated evidence separated from the primary result](accuracy.svg)

[Aggregate metrics and model hashes](audit.json) · [Training](../../benchmarks/flagship_v2.py) · [Evaluation](../../benchmarks/release_audit.py)

## Where the Difference Comes From

| Evidence | Original | v1 | v2 | v2 minus original, paired 95% interval in percentage points |
|---|---:|---:|---:|---:|
| iNaturalist wildlife audio | 30/90 | 30/90 | 63/90 | +21.1 to +51.1 |
| UCF101 video | 91/120 | 98/120 | 102/120 | +1.7 to +16.7 |
| CIFAR-10 images | 175/200 | 177/200 | 175/200 | 0 to 0 |
| Kev decision-v2 text | 666/896 | 652/896 | 672/896 | −1.8 to +3.1 |
| TreasuryDirect PDFs | 90/120 | 90/120 | 90/120 | 0 to 0 |
| **Primary** | **1,052/1,426** | **1,047/1,426** | **1,102/1,426** | **+1.6 to +5.4** |

Relative to v1, v2 fixed 120 errors and introduced 65. The gain was **3.9 points** with a paired 95% interval of **+2.0 to +5.7 points**. Multiclass Brier score fell from 0.414 to 0.340. Top-label calibration error with ten equal-width bins fell from 0.145 to 0.063. Lower is better for both metrics.

Relative to the original projection, wildlife and video account for 44 of the 50 net gains. Single-image and single-document inputs keep the original projection with a refitted temperature. The text change is inconclusive. Amazon review ratings fell from 31 to 24 correct out of 64 and BoolQ fell from 54 to 48. The [per-source results](audit.json) include both improvements and regressions.

Each Treasury report had two questions. All three systems correctly identified **60/60** security types and answered only **30/60** percentage comparisons correctly. The second score is chance level on the balanced split. Avoid relying on the checkpoint for numeric thresholds or financial decisions.

## Separate Stress Tests

| Evidence | Original | v1 | v2 |
|---|---:|---:|---:|
| Text rendered as PDF | 207/320 | 206/320 | 207/320 |
| Reservation PDF + transfer text | 239/256 | 238/256 | 239/256 |

Rendered PDFs reuse 192 text groups. The second task uses a generated layout and wording withheld from training. Each of 32 bookings pairs two prices with two transfers in all four combinations. V2 got 128/128 exact-match questions and 111/128 three-way payment comparisons correct. This result covers a controlled template, not arbitrary receipts.

## How the Audit Works

We froze the fitted tensors before scoring these groups. “New” means outside MMev training, development, calibration and earlier flagship panels. Backbone pretraining overlap is unknown. Inputs and tasks may resemble training. We checked group separation and exact file and request reuse across splits. Labels, source IDs and file names stay outside model calls.

- [Wildlife](../../benchmarks/release_audio.py) uses the first five seconds of 90 research-grade observations, 30 per animal group. All observers are disjoint from the prior 372. Observation dates vary by class. Season and background calls can influence accuracy. The learner used two previous audio research panels as training data, totaling 240 recordings. Their scores are excluded.
- [TreasuryDirect](../../benchmarks/release_documents.py) supplies original PDF reports from May–December 2026, with [separate structured labels](https://www.treasurydirect.gov/TA_WS/securities/auctioned?format=json). The sample covers two layouts from one agency, with 15 reports per security type and threshold outcome.
- [Kev decision-v2](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals/decision-v2) supplies 64 additional clean test groups from each of ten sources. Banking77 exceeds the 26-option limit. These are MMev results on a subset of Kev’s data. Kev, Jev and Google Decisions were not run.
- [Image and video selection](../../benchmarks/flagship_data.py) takes the next 20 CIFAR-10 test images per class by fixed hash rank and six previously unused UCF101 training-partition video groups per action. The two questions per video ask for classification and verification. V2 scored 51/60 on each. Only the first two seconds of silent video are used.

Intervals resample complete groups within each source 10,000 times, preserving questions that share evidence. The primary set has 1,050 groups. The aggregate weights each decision equally, so text contributes 896/1,426. Intervals describe this mix, with no adjustment for multiple comparisons.

## Earlier Regression Checks

The earlier panels influenced development. Treat them as diagnostics. V2 scored 868/994 on v1’s primary panel, up from 817/994. Excluding spoken digits the comparison is 468/594 versus 439/594. V2 scored 77/80 on ESC-10 fold five, 400/400 on the earlier AudioMNIST confirmation sample, 108/160 on paired image and audio, 30/40 on research PDFs and 528/764 on Kev transfer-v4 test. The USGS chart and JSON task remains at 50/100.

## Reproduce

Install the [benchmark dependencies and pinned original backbone](../../README.md#train-and-evaluate-a-shared-decision-layer). Use a new private data cache for a fresh run. Run the v1 training command there first if comparing both fitted layers. The commands below assume that folder exists. Remove `--compare-v1` and its argument to evaluate v2 against the original projection alone.

```sh
python benchmarks/flagship_v2.py --prepare --model-path models/gemma --output checkpoints/MMev-Multimodal-E2B-v2
python benchmarks/release_audit.py --prepare --model-path checkpoints/MMev-Multimodal-E2B-v2 --compare-v1 checkpoints/MMev-Multimodal-E2B-v1 --report runs/v2.json --save-reference runs/v2.npz --require-pass
python benchmarks/flagship_chart.py runs/v2.json runs/figures
```

The chart needs both fitted checkpoints. The private reference contains probabilities, model identifiers and hashes of the ordered requests. Keep it out of Git. After offline scoring finishes, load the v2 model in the playground on port 8012, then run the following command in another terminal. Only the server needs to hold a backbone in memory.

```sh
python benchmarks/flagship_replay.py runs/v2.npz --port 8012 --report runs/serving.json
```

The replay sends only requests to the loopback server. It checks the model identity and request ordering, and fails for changed top choices or a maximum probability difference of at least 0.0001. These are engineering checks for this candidate. They do not establish deployment safety or licensing.
