# Transfer-v4 on the same examples as Kev

![Per-source test accuracy for MMev and Kev](test.svg)

[Kev's chart](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/scripts/plot_family.py) uses the clean section. Development and test each contain **764 records**. Accuracy covers 656 clean decisions across 11 sources. The other 108 records measure permutations and none-of-the-above variants separately. Underlines mark the best observed score, including ties.

## Test comparison

| System | Correct / 656 | Accuracy | Brier ↓ |
| --- | ---: | ---: | ---: |
| [MMev · Gemma 4 E2B IT](gemma-test.json) | 469 | 71.49% | .500 |
| [MMev · Qwen3.5 9B 4-bit](qwen-test.json) | 504 | 76.83% | .319 |
| Qwen with calendar arithmetic | 508 | 77.44% | .306 |
| Same predictions with development temperature | 508 | 77.44% | .292 |
| [Qwen with calendar arithmetic and policy rules](policy-test.json) | **555** | **84.60%** | .225 |
| Same rules with development temperature on fallback | **555** | **84.60%** | **.220** |
| Kev 0.8B | 457 | 69.66% | .397 |
| Kev 4B | 550 | 83.84% | .224 |
| Kev 9B | 559 | 85.21% | .199 |
| Kev 27B | 583 | 88.87% | .154 |

The [reference file](references.json) links scores to Kev's [release reports](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/release). We checked all four [locked reports](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/locked) against the [manifest](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals/v4/transfer-v4/manifest.json) and reproduced the released accuracies from per-task counts. Jev and Google Decisions have no matched test numbers in these reports. No hosted model calls were made.

**Interpret the five-decision gap to Kev 4B cautiously.** MMev uses a larger backbone and generates an expression for a new policy. Training and inference budgets differ. Kev published aggregate scores, so we cannot estimate a paired interval against Kev. We had already seen our baseline test results when we chose policy reasoning as the next problem. This is a repeat evaluation on a public test split. We selected prompts and checks on development and froze them before running the new test comparison.

## Policy results

The policy variant changes **55 decisions**, fixing 51 and breaking four. The gain over Qwen with calendar arithmetic is **7.16 percentage points**. The paired 95% bootstrap interval is **+4.22 to +10.29 points**. We sampled all 544 group IDs with replacement 10,000 times using seed 2026, keeping related cases together. This measures variation across sampled groups and does not account for prior use of the suite.

| Clean test cases | Calendar | With rules |
| --- | ---: | ---: |
| Deadline | 27/40 | 40/40 |
| Authorization | 40/40 | 40/40 |
| Combined rule | 22/32 | 31/32 |
| Negated rule | 18/32 | 24/32 |
| Rule with exception | 13/32 | 32/32 |
| Six other sources combined | 388/480 | 388/480 |
| Groups with every member correct, among groups of two or four | 30/64 | 61/64 |

The last row checks consistency and is separate from the accuracy denominator. In 24 groups, the same input and question appear twice. Counting only the first occurrence of each distinct request gives **494/632 → 533/632** with a paired interval of **+3.86 to +8.66 points**. No clean request was identical across development and test. For both variants the permutation score was 27/36, none present 24/36 and none absent 25/36. Choice validation sorts the keys, limiting what the permutation results say about order sensitivity.

### How the policy path works

1. The [calendar helper](../../mmev/policy.py) computes a signed calendar-day difference for two explicit ISO or English dates. On its own it fixed five test errors and introduced one. It has no business-day or holiday logic.
2. For a state with exactly `policy` and `case`, MMev identifies named fields in an object or simple English assertions. Qwen sees the policy, typed field names, question, outcome descriptions and any unparsed context. The translator receives no benchmark metadata or labels. Field names and residual prose can still contain personal information.
3. Qwen greedily generates up to 128 tokens for a conditional expression. A bounded interpreter checks both branches, option names, fields, types, numeric literals and permitted operations. It supports comparisons, Boolean logic, integer addition and subtraction. It never executes generated Python. A well-formed expression can still misread the rule.
4. MMev caches up to 128 translations per instance by prompt. It recomputes the answer for each case. Rejected expressions and unsupported cases go to direct scoring with the calendar helper. A cache miss can cost a generation plus a direct scoring pass. We make no latency or compute advantage claim.

We reused the previous Qwen probabilities after verifying the full baseline reports against the pinned inputs. The policy path answered 136/656 clean test questions and got 127 right. The remaining 520 kept their baseline answers. Scores for rules use one smoothed development accuracy, (132 + 1) / (136 + 2), with the remaining mass spread uniformly over the other options. This is a group estimate, so it cannot distinguish reliable from risky rules within that group.

The optional temperature of 1.791678 comes from the original calendar scorer on clean development data. We apply it only to direct scores. On test it lowers the combined Brier score from .225 to .220 and ten-bin calibration error from .050 to .035. Brier sums the squared probability errors across options and averages across cases. No model weights were updated.

### A separate policy test

We applied the same settings to [all four contrastive families](contrastive-test.json) in Kev’s [decision-v2 test set](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals/decision-v2). These include age, quantity, spend thresholds and return windows. This subset contains 160 clean decisions in 80 pairs and 36 variants. It does not represent the entire decision-v2 suite.

The baseline got **155/160**, and the new path got **156/160**. Complete pairs improved from 75 to 76. One return-window answer changed. The paired 95% interval includes zero (0 to +1.88 points). The four remaining misses concern quantity limits. Without temperature, Brier improved from .061 to .053. Transferring the temperature from transfer-v4 raised the candidate Brier to .080. Estimate confidence on data representative of your application.

## Tool selection

On [Kev’s When2Call test sample](when2call-test.json), MMev improved from 89/150 (59.33%) to 93/150 (62.00%). The [optional adapter](../../mmev/routing.py) expands JSON tool definitions, repeats required arguments and tells Qwen to check applicability and missing information. Both arms used the same Qwen weights and four options, without the calendar or policy interpreter. No tools were executed.

| Expected action on test | Original | Explicit requirements |
| --- | ---: | ---: |
| A tool can handle the request now | 42/50 | 45/50 |
| Ask the user for missing information | 20/50 | 16/50 |
| The available tools cannot help | 27/50 | 32/50 |

Of 29 changed decisions, 13 were fixes, nine were regressions and seven switched between incorrect options. The paired 95% interval for the accuracy change was −3.33 to +8.97 points. **The adapter performs worse when clarification is needed**, also seen on [development](when2call-dev.json). It stays opt-in. Raw Brier fell from .587 to .506. With one temperature fitted per arm on development, test Brier fell from .522 to .486.

This is the When2Call portion of [Kev devtools-v1](https://github.com/jaredpalmer/kev/tree/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals/devtools-v1). Direct response remained an option but was never a target in either sample. This setup cannot measure direct-answer accuracy or reproduce Google's Decisions evaluation.

## Development comparison

![Per-source development accuracy for MMev, Kev and Jev](development.svg)

On [development](policy-dev.json), the policy path moved MMev from 500/656 to 552/656. Jev scored 562/656. These were the cases used to refine translation and validation. The rule combinations differ on test. Published development runs can also differ from the released checkpoints.

| Matched development slice | MMev baseline | MMev with adapter | Jev via Kev |
| --- | ---: | ---: | ---: |
| [Transfer-v4, 11 sources](policy-dev.json) | 500/656 | 552/656 | [562/656](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jev-transfer-v4/report.json) |
| [Decision-v2, four policy families](contrastive-dev.json) | 155/160 | 155/160 | [141/160](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jev-decision-v2/report.json) |
| [Devtools-v1, When2Call](when2call-dev.json) | 90/150 | 96/150 | [114/150](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/runs/jev-devtools-v1/report.json) |

**Where did the 14-answer lead on decision-v2 come from?** MMev got 40/40 return windows right versus Jev’s 23/40. Jev answered three more quantity-limit cases correctly (38 versus 35). Both got all 80 age and spending cases right. The Qwen baseline with calendar arithmetic already had this lead. Adding policy translation left the development answers unchanged.

The first two rows compare the calendar scorer with policy interpretation enabled or disabled. The last row compares the original tool input with explicit requirements. We matched the Jev reports to the suite manifests, development file hashes and clean counts per task. Kev reports the gateway alias for Jev without a provider revision. These are historical results on different tasks, so we do not average them or infer a general ranking.

## Try a policy

Install the repository and MLX on Apple silicon. These settings reproduce the benchmark configuration. Select your own calibration values before relying on probabilities for a new workload.

```python
from mmev.mlx import qwen_text
from mmev.schema import DecisionRequest

model = qwen_text(calendar=True, policy_confidence=133 / 138, temperature=1.7916781535177264)
for kg in (12, 13):
    request = DecisionRequest(
        state={
            "policy": "A parcel qualifies if its weight is at most 12 kg.",
            "case": {"weight_kg": kg},
        },
        questions={"parcel": {"type": "noul", "instructions": "Does the parcel qualify?"}},
    )
    print(kg, model.predict(request).answers["parcel"].noul)
```

Omit `policy_confidence` to disable translation. The Python adapter uses a local Qwen checkpoint. The browser demo and the standard Gemma scorer are unchanged. For another generator, pass a callable returning a single expression to `mmev.policy.PolicyCompiler`. Its `resolve(state, question)` method returns the winning key, expression and field order, or `None` when it declines.

## Reproduce

```sh
python -m pip install -e .
python benchmarks/transfer.py --engine gemma --out runs/transfer
# The MLX adapter requires Apple silicon.
python -m pip install mlx-lm==0.32.2
python benchmarks/transfer.py --engine qwen --out runs/transfer
python benchmarks/decision_checks.py --out runs/transfer
```

Use `--track policy` or `--track tools` with `decision_checks.py` to run one track. These runs used MLX 0.33.0, MLX LM 0.32.2, Transformers 5.27.1, PyTorch 2.16.0 and NumPy 2.5.5. Each report contains aggregate metrics only.

The default engines use pinned [Gemma](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) and [Qwen](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit/tree/8b2b98c00a6b4d291155e4890773ca8f769aee53) checkpoints. The scripts check dataset hashes. The chart generator `python benchmarks/transfer_chart.py` reads the published aggregates in this directory and refreshes external references at pinned revisions. The CLI's `kev-transfer-dev` and `kev-transfer-test` suites include all 764 rows. Use the scripts for the clean-only comparison.
