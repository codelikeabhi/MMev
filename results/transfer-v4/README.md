# Transfer-v4 on the same examples as Kev

![Per-source test accuracy for MMev and Kev](test.svg)

[Kev's figure source](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/scripts/plot_family.py) reads its `clean` section. Both development and test contain **764 records**. Each split's accuracy uses 656 clean decisions, with 36 permutations and 72 none-of-the-above variants reported separately. The chart uses all 11 test sources. Each source's best observed score is underlined, including ties. The [reference file](references.json) gives the exact source paths and numbers. We verified all four [locked test reports](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/locked) against the same [suite manifest](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals/v4/transfer-v4/manifest.json) and checked that their task counts reproduce the released overall accuracies.

## Independent test

| System | Accuracy | Brier ↓ |
| --- | ---: | ---: |
| [MMev · Gemma 4 E2B IT](gemma-test.json) | 469/656 · 71.49% | .500 |
| [MMev · Qwen3.5 9B 4-bit](qwen-test.json) | 504/656 · 76.83% | .319 |
| MMev · Qwen with calendar calculation | 508/656 · 77.44% | .306 |
| Same decisions with temperature fitted on development | 508/656 · 77.44% | .292 |
| Kev 0.8B | 69.66% | .397 |
| Kev 4B | 83.84% | .224 |
| Kev 9B | 85.21% | .199 |
| Kev 27B | 88.87% | .154 |

Kev test accuracy and Brier scores in this table come from its [release candidate reports](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/release). There is no matched Jev test or Google Decisions result in these reports. MMev did not make hosted calls. Differences across systems include model size, training and inference. The experiments do not establish superiority over the larger systems.

## Development comparison

![Per-source development accuracy for MMev, Kev and Jev](development.svg)

Jev's score is available on development. This chart uses the published development runs, which can differ from the released checkpoints. The rules and examples also differ between splits.

## What changed

The [Gemma development run](gemma-dev.json) exposed errors on date arithmetic. We evaluated a deterministic, optional helper with the [Qwen scorer](../../mmev/mlx.py). It adds the signed day difference when a text contains exactly two explicit ISO dates or English dates such as July 4, 2026. It does not inspect the source, task ID or label. This is a development-informed intervention. It computes calendar days, with no holidays or business-day policy.

On [development](qwen-dev.json), the helper fixed eight errors and introduced one. On test it fixed five and introduced one. The paired 95% test interval for the change was 0.00 to +1.38 points. There is no clear improvement beyond these cases. The test contains different rule combinations from development. Qwen with calendar arithmetic answered all 80 SciQ items correctly and only 13/32 of the exception rules. These two results distinguish factual retrieval from applying an unfamiliar policy.

For Qwen with calendar arithmetic, the 108 test variants scored 27/36 permuted, 24/36 none present and 25/36 none absent. Standard choice validation sorts label keys. Consequently the permutation subset cannot establish robustness to arbitrary prompt order.

The evaluated engines use one answer position and their normal option logits. We fit no task weights on this suite. The optional calibration row fits one scalar on clean development targets alone and cannot change the highest probability label. Brier sums squared errors over all options and averages over cases. Intervals resample the suite's group IDs together 10,000 times with seed 2026. We have no paired predictions for the externally published scores.

## Reproduce

```sh
python benchmarks/transfer.py --engine gemma --out runs/transfer
# The MLX adapter requires Apple silicon.
python -m pip install mlx-lm==0.32.2
python benchmarks/transfer.py --engine qwen --out runs/transfer
```

The default engines use pinned [Gemma](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) and [Qwen](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/8b2b98c00a6b4d291155e4890773ca8f769aee53) checkpoints. The chart generator `python benchmarks/transfer_chart.py` reads the published test and development JSON in this directory and refreshes external references at pinned revisions. The CLI's `kev-transfer-dev` and `kev-transfer-test` suites cover all 764 rows. Use the script for the clean-only comparison.
