# Paired Decisions on JevBench

The [v4 follow-up](../flagship-v4/README.md#testing-a-token-budget) scored 154/231 with direct scoring, 155/231 with review on every question and 162/231 with an exploratory token budget. The comparisons below use the earlier direct checkpoints.

MMev Multimodal E2B v2 and v3 each answered **154 of 231 public text questions correctly (66.7%)**. All of the systems with per-item outcomes got all 48 easy questions right. Hard questions account for 40 of the 46 additional correct answers from Jev 1.13.0.

| System | Evidence | Easy / 48 | Original / 72 | Hard / 111 | Overall / 231 |
|---|---|---:|---:|---:|---:|
| MMev v2 and v3 | Local, identical outcomes | 48 | 65 | 41 | 154 (66.7%) |
| Kev 0.8B v1.0 | Local | 48 | 59 | 39 | 146 (63.2%) |
| Kev 0.8B r15 | Published | 48 | 59 | 40 | 147 (63.6%) |
| Kev 4B r10 | Published | 48 | 67 | 60 | 175 (75.8%) |
| Jev 1.13.0 | Published | 48 | 71 | 81 | 200 (86.6%) |

**Google Decisions** has a separate same-data aggregate. [Decagon's Decibel model card](https://huggingface.co/decagon-ai/Decibel-30B-A3B-v0/blob/297fd7ec42fc98f6a480e2348e3f002f86ad409b/README.md#L86-L95) reports **93.1%** exact-label accuracy for Gemini Decision 1. The three files at [the revision Decagon evaluated](https://github.com/fstandhartinger/jevbench/tree/51a8d73fa798aa337bb1b26abd10995c0ab847e9/datasets/public) have the same SHA-256 hashes as ours. The card lacks individual predictions, so we cannot compute paired errors or verify Decagon’s request formatting. Jev and Google scores come exclusively from published evidence. The comparison excludes newer revisions without matched public results.

[v2 scores and model identities](paired.json) · [v3 scores and model identities](paired-v3.json) · [Scoring code](../../benchmarks/competitors.py)

## Where the Systems Differ

| Reference | Only MMev right | Only reference right | MMev difference in accuracy, percentage points | Paired 95% interval |
|---|---:|---:|---:|---:|
| Kev 0.8B v1.0, local | 33 | 25 | +3.5 | −3.1 to +10.0 |
| Kev 0.8B r15 | 32 | 25 | +3.0 | −3.6 to +9.7 |
| Kev 4B r10 | 16 | 37 | −9.1 | −15.6 to −2.6 |
| Jev 1.13.0 | 3 | 49 | −19.9 | −25.7 to −14.5 |

Both MMev checkpoints produced identical correct and incorrect item IDs. The v3 changes target audio and visual inputs. The differences from both Kev 0.8B runs are inconclusive. The local and published Kev 0.8B runs differ in correctness on a single long-policy question. We have not isolated the cause.

MMev struggles with multi-step reasoning (6/18 versus Jev’s 15/18) and long policy documents (4/19 versus 12/19). Temporal and numerical questions were difficult for both systems (2/15 and 4/15). These small groups help identify problems to investigate. They provide limited evidence about a wider population.

Each decision counts once. The interval resamples 195 groups with replacement 10,000 times using seed 2026, keeping the 36 paraphrase pairs together. It captures variation across groups under this sampling model. It omits uncertainty from model selection, provider revisions and runtime differences. No adjustment for multiple comparisons was made.

## Scope and Sources

- [Benchmark Heaven’s public JevBench tasks](https://github.com/fstandhartinger/jevbench/tree/609a664e81f46e03731600bd7bd9f1b7a61257c5/datasets/public) provide the states, questions, label sets and answer key. We use the 231 public items only. Sealed items, composite scores and media tasks are excluded. Earlier MMev audits used these items. The [v2 training recipe](../../benchmarks/flagship_data.py) uses Kev decision-v2 for text. We found no identical states across these JevBench items and the decision-v2 train, development or calibration files. Pretraining overlap is unknown.
- [Benchmark Heaven’s v1.3.0 public outcomes](https://github.com/fstandhartinger/jevbench/blob/609a664e81f46e03731600bd7bd9f1b7a61257c5/results/v1.2/jevbench-v1.2-per-task.json), accessed 2026-12-20, identify the correct and incorrect Jev answers by task ID. The report verifies the IDs, families and question types. The artifact’s SHA-256 is `c772b3b85809f483449ec2a6ae0272347371ed5f40f7faff8394ecf4ee22ae7c`.
- [Jared Palmer’s Kev runs](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jevbench-public) supply raw distributions and summary records. We verified canonical dataset hashes, labels, predictions, totals and complete coverage for both releases.
- MMev sees the same state, instructions and rubric through its regular adapter. Local scoring uses the most probable label, including on ordinal rubrics. Ties use the first label in JevBench order. Each system retains its own tokenizer, prompt formatting and model-specific input representation. MMev serializes structured states as JSON text. Hardware testing here was limited to Apple silicon.

## Reproduce

Install MMev and load the [v2 checkpoint](../flagship-v2/README.md#reproduce) in the local playground. Save each model’s item-level outcomes privately. You can unload it before starting another model.

```sh
python benchmarks/competitors.py --mmev-port 8012 --out runs/mmev.json
python benchmarks/competitors.py --compare runs/mmev.json --out runs/paired.json
```

To repeat the independent local Kev run, use [the pinned Kev source](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c) and [the 0.8B v1.0 adapter](https://huggingface.co/jaredpalmer/kev-0.8b/tree/bf75a6a8848ea6960ff2ed108d9ed44c2941174f). Start this in a separate Kev checkout with its own dependencies.

```sh
uv run --frozen --extra serve python -m kev.serve --run jaredpalmer/kev-0.8b@bf75a6a8848ea6960ff2ed108d9ed44c2941174f --port 8724
```

The local run used MLX with bfloat16 weights, disabled prefix caching, and resolved the verified adapter and [base](https://huggingface.co/Qwen/Qwen3.5-0.8B-Base/tree/dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68) from disk. Set `KEV_PREFIX_CACHE=0` before starting Kev for the same cache setting. In the MMev environment, collect the scores and combine the runs.

```sh
python benchmarks/competitors.py --kev-port 8724 --out runs/kev.json
python benchmarks/competitors.py --compare runs/mmev.json runs/kev.json --out runs/with-kev.json
```

The comparison downloads only hash-pinned source files. Inference stays on localhost. For a different MMev checkpoint, load it into the playground, collect its outcomes under a fresh filename and repeat the comparison with the saved Kev results.
