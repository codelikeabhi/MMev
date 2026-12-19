# Which encoder blocks does a decision need?

[Run the local playground](../../README.md#compact-playground) · [Download the heads](https://github.com/codelikeabhi/MMev/releases/tag/v0.4.0) · [Reproduce the experiment](../../benchmarks/text_depth.py)

We fit one classifier per layer of the same frozen [BGE Small English v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a). The validation split chooses a single stopping point per task. It stays fixed for every future input. The selected model loads only those transformer blocks. No generative model or next-token prediction is involved.

## External tests

| Task and measurement file | Exit | Selected | Full 12 | Change in points [95% interval] | Fixed / broken |
| --- | ---: | ---: | ---: | ---: | ---: |
| [TREC](trec.json) | 9 | 476/500 | 458/500 | +3.60 [+1.60, +5.60] | 22 / 4 |
| [AG News](ag_news.json) | 10 | 6,785/7,600 | 6,789/7,600 | −0.05 [−0.53, +0.42] | 167 / 171 |
| [DBpedia](dbpedia_14.json) | 7 | 67,536/70,000 | 66,665/70,000 | +1.24 [+1.08, +1.41] | 2,182 / 1,311 |

A fix means the selected depth got an example right where the full classifier failed. A break means the reverse. The AG News interval includes zero. The two positive intervals describe the test examples conditional on this training draw. They do not measure training-seed variation or guarantee future performance.

| Task | Brier, selected / full ↓ | Log loss ↓ | Calibration error ↓ | Elapsed seconds ↓ |
| --- | ---: | ---: | ---: | ---: |
| TREC | .080 / .137 | .206 / .310 | .024 / .020 | 0.248 / 0.243 |
| AG News | .166 / .166 | .342 / .341 | .016 / .012 | 12.26 / 13.00 |
| DBpedia | .054 / .074 | .122 / .161 | .008 / .011 | 88.94 / 134.22 |

A single timed pass on Apple M5 Pro, MPS, float32, four CPU threads, sorted by input length in batches of 48. Times include tokenization and readout. They exclude model loading and scoring the metrics. The prefix ran first. TREC shows why counting skipped layers alone cannot establish a speedup. Brier is the sum of squared class errors per example. Calibration uses ten equal-width confidence bins.

## Test accuracy by layer

The [local interactive chart](../../README.md#compact-playground) under **Text & JSON** uses the official test splits at every depth. Bold entries mark the exits chosen on validation before looking at these curves. The published exits stay fixed even where another layer scores higher. The other layers are exploratory comparisons.

| Layer | TREC · 500 | AG News · 7,600 | DBpedia · 70,000 |
| ---: | ---: | ---: | ---: |
| 1 | 83.60% | 87.37% | 93.17% |
| 2 | 86.60% | 87.75% | 94.32% |
| 3 | 87.80% | 87.76% | 94.73% |
| 4 | 91.40% | 88.20% | 95.23% |
| 5 | 92.20% | 88.04% | 95.72% |
| 6 | 94.20% | 88.13% | 96.15% |
| 7 | 94.00% | 88.50% | **96.48%** |
| 8 | 94.60% | 88.72% | 96.57% |
| 9 | **95.20%** | 88.66% | 96.47% |
| 10 | 94.80% | **89.28%** | 96.62% |
| 11 | 92.20% | 89.51% | 95.61% |
| 12 | 91.60% | 89.33% | 95.24% |

[Exact test counts](../../mmev/playground/test-profiles.json) come from a [second pass](../../benchmarks/text_profile.py) over 78,100 examples. We rebuilt each readout using the original 3,600 training examples per dataset. A single encoder pass collects all layer representations for each batch. Positive temperature scaling preserves the winning class. At the selected and final layers we require the same correct counts as the original independent runs. Changing the deployment depth based on this table would require fresh evaluation data.

## Protocol and limits

1. Use [TREC coarse labels](https://cogcomp.seas.upenn.edu/Data/QA/QC/), [AG News](https://huggingface.co/datasets/fancyzhx/ag_news/tree/eb185aade064a813bc0b7f42de02595523103ca4) and [DBpedia 14](https://huggingface.co/datasets/fancyzhx/dbpedia_14/tree/9abd46cf7fc8b4c64290f26993c540b92aa145ac). Concatenate title and content for DBpedia. Use the official test splits in full. The script verifies each file by SHA-256.
2. Start with the TREC training pool or a seeded sample of 6,000 official training rows for each larger dataset. Remove repeated inputs and any sequence also present in the test inputs after tokenization, including truncation to 256 tokens. Test labels play no part in the split. Shuffle with NumPy seed 2026. Use 3,600 examples to fit, 1,000 to choose depth and 400 for temperature scaling. No oversampling.
3. Average all non-padding token states including special tokens at each layer. Fit standardized, length-normalized ridge regression with penalty 0.1 at every depth. Choose the earliest layer within 0.5 percentage points of the highest validation accuracy. Compare its calibrated readout with the identically trained last-layer readout. A 32-item spot check per task verified the separately loaded prefix against the intermediate hidden states.
4. Compute paired percentile intervals from 10,000 bootstrap samples, grouping identical token sequences. The task choice and design were exploratory. BGE pretraining overlap is unknown. These supervised results do not measure zero-shot performance on unfamiliar decisions.

## Use a classifier

Install MMev, download a head from the release and provide its matching depth. The release also contains a 12-layer head for each task, named with the suffix `-full`. English inputs are truncated on the right after 254 wordpieces. A classifier will always pick one of its trained labels.

```sh
curl -fLO https://github.com/codelikeabhi/MMev/releases/download/v0.4.0/trec.safetensors
```

```python
from mmev import BertTextEncoder, Specialist

model = Specialist.load(BertTextEncoder(layers=9), "trec.safetensors")
print(model.classify("Where was the first modern Olympic Games held?"))
```

For a custom fixed choice, pass three disjoint lists of `(text, option_key)` pairs to `fit_text(question, train, validation, calibration)`. The question is an MMev `Choice`. Include all labels in training. Save `plan.selected.save("head.safetensors")` and record `plan.layers`, the checkpoint and token budget. Set aside a fourth split for final evaluation. Release `plan.full` and the full training model when finished to reclaim memory.

## Reproduce

```sh
python -m pip install -e '.[serve]' pyarrow
python benchmarks/text_depth.py --out runs/text
python benchmarks/text_profile.py --out runs/test-profiles.json
python -m pip install onnx onnxruntime playwright
python benchmarks/export_browser.py runs/text runs/web/assets
mmev playground
# In another terminal with this environment activated
python benchmarks/browser_parity.py runs/text
```

The browser check requires Chrome. It uses 100 random public test inputs per task, sampled without replacement with seed 2026. The [browser check](browser-check.json) matched all 300 token sequences and all 600 top choices, including full-depth comparisons. The largest absolute probability difference was below 0.000004. It used the local static build and CPU Python inference. The full test results above are from Python. The browser's small English WordPiece implementation may differ on special tokens and Unicode.

The [local launcher](../../mmev/local_playground.py) verifies the downloadable bundles and serves them alongside the [interface](../../mmev/playground) on loopback. The text bundle contains separate ONNX stages ending at blocks 7, 9, 10 and 12. Each uses the output from the previous stage. With comparison disabled the runtime stops at the chosen layer. The bundle transports large constants as float16 and computes in float32. It includes the BGE license, ONNX Runtime Web 1.24.3 WASM files, license and third-party notices. Neither an API key nor a hosted inference service is required.
