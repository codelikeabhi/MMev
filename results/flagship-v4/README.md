# MMev Multimodal E2B v4

**V4 Core is a research preview.** It adds the question-type classifier and keeps v3 Core’s sentiment decisions. The full v4 experiment includes both new classifiers. The three comparisons below informed this choice.

[Model card and checkpoint](https://huggingface.co/abhishekdotai/MMev-Multimodal-E2B-v4-core) · [Run the pinned release](../../README.md#run-v4-core) · [Try the document classifier](#try-the-document-classifier)

## Confirmation after selection

We froze Core and selected 280 additional files from the same source test sets. The inputs were distinct from the three selection panels. We used the landscape template again. All 14 net gains came from TREC. The full set improved from **267/360 to 281/360** correct, a gain of 3.89 percentage points with a paired 95% interval of +1.67 to +6.11 points. Core corrected 16 decisions and introduced two errors. The remaining 160 news and sentiment distributions were unchanged.

![Paired accuracy changes on the separate confirmation set and the three selection panels](documents.svg)

| Confirmation task | v3 Core | v4 Core |
|---|---:|---:|
| TREC question type | 156/200 | 170/200 |
| AG News topic | 31/40 | 31/40 |
| AG News binary checks | 71/80 | 71/80 |
| SST-5 sentiment | 9/40 | 9/40 |

The [confirmation report](confirmation.json) records the request hash, both head identities and grouped intervals. TREC rose from 78% to 85% with a paired 95% interval of +3 to +11 points. The remaining eligible TREC groups cover five of six classes. No abbreviation cases remained. This TREC-heavy sample estimates performance on that particular mix. The low sentiment accuracy remains an open problem.

## Full v4 experiment

On **240 new landscape PDFs**, v4 corrected 12 errors and introduced four. Both checkpoints answered all 400 questions. The gain was 2.0 percentage points with a paired 95% interval from 0.0 to 4.0. The evidence for improvement is strongest on TREC question types.

| New task | v3 Core | v4 | Change in points | Paired 95% interval |
|---|---:|---:|---:|---:|
| TREC question type | 60/80 | 66/80 | +7.5 | +1.25 to +15.0 |
| SST-5 review sentiment | 27/80 | 29/80 | +2.5 | −5.0 to +8.75 |
| AG News topic | 66/80 | 66/80 | 0 | 0 to 0 |
| AG News binary checks | 137/160 | 137/160 | 0 | 0 to 0 |

Only 30 of the 160 binary questions had a positive answer. A constant negative prediction would score 130/160. The [new panel](documents.json) also measures confidence. The multiclass Brier score fell from 0.502 to 0.365 and mean negative log likelihood from 1.621 to 0.956. Lower values indicate better probability estimates under both metrics.

On [both earlier panels](previous.json), sentiment lost one correct answer. TREC improved on all three panels. As a result, the default training recipe includes only the TREC classifier. The earlier panels helped select Core and cannot independently confirm its performance.

| Earlier panel | v3 Core | Full v4 | TREC | SST-5 | AG News |
|---|---:|---:|---:|---:|---:|
| Kev decision-v2 test groups | 207/320 | 212/320 | 41 → 47 | 21 → 20 | 145 → 145 |
| Kev decision-v2 development groups | 289/400 | 297/400 | 55 → 64 | 32 → 31 | 202 → 202 |

[Media regression checks](media.json) compared full v4 with v3 Core. All 400 probability distributions were identical. Each scored 187/200 on CIFAR-10, 77/80 on ESC-10 and 102/120 on UCF101. The 60 videos each have two decisions. These are replays of earlier panels.

### How the readout works

V4 preserves all 31 tensors from v3 Core. The two new classifiers reuse the same forward pass. TREC combines the mean and standard deviation of page tokens with the language model’s final representation of that page and question. SST-5 uses the final representation alone. The model still sees the document in both cases. Each classifier adjusts the original decision logits only for a single PDF and an exact trained question schema, including the ordered options. Other questions, multiple files and custom instructions retain the previous path. This is a limited classification experiment. The earlier [percentage calculation](../flagship-v3/README.md#arithmetic-on-real-pdfs) remains a separate opt-in tool.

The [training recipe](../../benchmarks/flagship_v4.py) ranks distinct normalized sentences by hash after excluding text from all four Kev decision-v2 splits. Per task it uses 800 training sentences and 128 separate development sentences, rendered into PDFs. We compared three representations and six strengths for a ridge classifier. Candidates had to improve development accuracy by at least three answers with no loss on either half, and reduce negative log likelihood after temperature scaling. The lowest qualifying loss won. [Selection results](selection.json) include class counts, temperatures and scores. These development scores influenced selection.

The [test builder](../../benchmarks/document_panel.py) uses the original test partitions of [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), [TREC](https://cogcomp.seas.upenn.edu/Data/QA/QC/) and [SST-5](https://huggingface.co/datasets/SetFit/sst5). It checks the source hashes, removes training and previous Kev evidence, and samples 80 files per family. Sampling cycles through available labels, so frequencies differ from the full test sets. Each file contains one rasterized page with no text layer. These are printable ASCII excerpts in a new layout. They do not cover general scans, tables or multilingual OCR. Earlier standalone text experiments used the TREC and AG News corpora. Backbone pretraining overlap is unknown.

Both checkpoints use the same frozen backbone bytes and receive identical requests. We keep all questions from the same file together in 10,000 paired bootstrap resamples within each family. Intervals describe sampling variation under that design, with no adjustment for multiple comparisons. Prior panels are regression checks.

## Text reasoning

The [development experiment](development.json) used 36 examples from each of nine source and question-type combinations in Kev transfer-v4 development. We used the first eligible records in file order. Ten scoring combinations were compared on 324 questions. Direct scoring got 217 right. Three alternatives tied at 231. We selected the one with the lowest mean negative log likelihood among the leaders. The development results are for tuning only.

The [review experiment](../../mmev/review.py) combines four measurements. Direct log probabilities have twice the weight of each other view. Two views display the labels in forward and reverse order, removing redundant letter IDs. A separate yes/no question checks each proposed answer and contributes its log odds. Answers are mapped back to the original labels before averaging. A temperature of 3.5 minimized development loss on a grid from 1 to 4 in steps of 0.5. The branches share a packed context when they fit. Otherwise the benchmark splits the request and counts reused context again.

| Independent test subset | Direct | Review |
|---|---:|---:|
| [AQuA-RAT](https://aclanthology.org/P17-1015/) arithmetic | 14/48 | 14/48 |
| [LogiQA](https://ijcai.org/Proceedings/2020/501) reasoning | 19/48 | 19/48 |
| [ARC-Challenge](https://arxiv.org/abs/1803.05457) science | 37/48 | 36/48 |
| **Total** | **70/144** | **69/144** |

Review corrected four decisions and lost five. Its paired 95% interval was −4.86 to +3.47 points. Mean Brier score fell from 0.783 to 0.615, but that comparison combines a change in scoring with a change in temperature. Input tokens rose from 21,087 to 78,951. [Full results](reasoning.json).

The [selection script](../../benchmarks/reasoning_panel.py) keeps the original alternatives and excludes malformed questions and duplicate choices. It ranks distinct normalized contexts by hash before selecting 48 per source. These subsets test specific forms of reasoning. They do not establish performance on the complete datasets. Rationales and answer keys stay outside the model input. All three test files are hash-pinned. Original data stays local under the source terms.


### JevBench

Full v4 scored **154/231** directly and **155/231** with review on the public JevBench text set. Review fixed 11 answers and lost 10. The paired 95% interval spans −3.96 to +4.78 points for the difference, resampling 195 groups together. Input tokens increased from 145,910 to 244,436. [Paired comparison](jevbench.json) · [Direct scores](paired-direct.json) · [Reviewed scores](paired-reviewed.json)

| Tier | Direct | Review |
|---|---:|---:|
| Easy | 48/48 | 48/48 |
| Original | 65/72 | 60/72 |
| Hard | 41/111 | 47/111 |
| Within hard, long policies | 4/19 | 8/19 |
| Within hard, multi-hop | 6/18 | 7/18 |
| Within hard, dates and numbers | 2/15 | 3/15 |

The same [matched references](../competitors/README.md) apply. Local Kev 0.8B scored 146/231. Published Kev 4B scored 175/231, Jev 1.13.0 scored 200/231, and Decagon reports 93.1% for Gemini Decision 1. The last result is aggregate only. We ran neither Jev nor Google. These are text comparisons, with no evidence of superiority on media.

### Confidence without extra inference

We tested a cheaper alternative after seeing the review results. Using only the direct development predictions, the same grid selected 3.5 for the additional temperature. We applied it to v4 Core's output probabilities with a floor of 10⁻⁸ before taking logs. This is an optional Python postprocessing step. It changes confidence and can change the expected value of an ordinal score.

| V4 Core text panel | Correct before and after | Brier score | Mean negative log likelihood | Expected calibration error |
|---|---:|---:|---:|---:|
| Original 144 questions | 70 | 0.783 → 0.619 | 1.865 → 1.215 | 0.321 → 0.079 |
| Next 144 questions | 69 | 0.768 → 0.622 | 1.761 → 1.212 | 0.320 → 0.049 |

The next 144 use positions 49–96 in each independent source’s hash order. No top option changed across either panel. Lower scores are better for each probability metric. The [playground API replay](temperature.json) used one direct decision per request. This calibration is specific to these text experiments. For a different model or distribution, choose a temperature on separate examples.

### Testing a token budget

After observing the tradeoff on JevBench, we tested one input-length rule. Count the tokens for direct and expanded requests before scoring. Review only when the expanded request fits in one packed pass with at most twice the direct input tokens. Otherwise use the direct decision with temperature scaling. No labels, benchmark IDs or difficulty tags enter the rule.

| JevBench run | Easy | Original | Hard | Total | Input tokens |
|---|---:|---:|---:|---:|---:|
| Direct, full v4 | 48/48 | 65/72 | 41/111 | 154/231 | 145,910 |
| Always review, full v4 | 48/48 | 60/72 | 47/111 | 155/231 | 244,436 |
| Budgeted review, v4 Core | 48/48 | 65/72 | 49/111 | **162/231** | 183,122 |

[Budgeted review](temperature.budget.json) activated on 75 of 231 questions, all in the hard tier. The two checkpoints have identical weights for text. Core omits the sentiment classifier for PDFs. The increase from 66.7% to 70.1% is **exploratory** because we chose the rule after seeing results on these same questions. The score does not establish a competitive lead. The budget run retained aggregate outcomes only, so we do not report a paired interval for its gain.

The rule spent 25.5% more input tokens than direct scoring. Token counts measure input size and exclude the CPU cost of estimating request length. They do not measure latency. None of the 288 independent short questions qualified for review. This confirms fallback behavior. A separate long-document reasoning test is still needed. The playground uses direct scoring by default.

## Reproduce

Use the [local training instructions](../../README.md#local-multimodal-checkpoints) to prepare v3 Core and its private data cache. Use the same cache for the earlier Kev, CIFAR-10, ESC-10 and UCF101 replays. Install the flagship extra and keep the original v2 test and development files. These commands use a new output directory for each run.

```sh
python -m pip install -e ".[serve,flagship]"
python benchmarks/flagship_v4.py --model-path checkpoints/MMev-Multimodal-E2B-v3-core --output checkpoints/MMev-Multimodal-E2B-v4-core
python benchmarks/flagship_v4.py --model-path checkpoints/MMev-Multimodal-E2B-v3-core --experimental-sentiment --output checkpoints/MMev-Multimodal-E2B-v4
python benchmarks/consistency.py --reference checkpoints/MMev-Multimodal-E2B-v3-core --candidate checkpoints/MMev-Multimodal-E2B-v4 --output runs/full --panels documents previous media
python benchmarks/consistency.py --reference checkpoints/MMev-Multimodal-E2B-v3-core --candidate checkpoints/MMev-Multimodal-E2B-v4-core --output runs/core --panels confirmation
python benchmarks/text_views.py --model-path checkpoints/MMev-Multimodal-E2B-v3-core --output runs/development.json
python benchmarks/reasoning_audit.py --model-path checkpoints/MMev-Multimodal-E2B-v4 --output runs/reasoning
mmev playground --offline --model-path checkpoints/MMev-Multimodal-E2B-v4-core --port 8014
```

With that playground running, use a second terminal for the API replay.

```sh
python benchmarks/text_calibration.py --port 8014 --output runs/temperature.json
python benchmarks/consistency_figure.py results/flagship-v4
```

To include a local Kev run, add `--kev runs/kev.json` to the reasoning audit after [collecting its results](../competitors/README.md#reproduce). The Jev and Google comparisons read pinned public artifacts only. Keep model folders, raw files and individual predictions private. The full checkpoints were physically tested on Apple silicon with Metal only.

### Try the document classifier

Save the following as a Python script. Supply a PDF containing a question such as “Where was the first modern Olympic Games held?” The decision classifies the expected answer type. Preserve the instructions and descriptions to activate the trained readout.

```python
from mmev import MMev, media

model = MMev.from_pretrained("checkpoints/MMev-Multimodal-E2B-v4-core")
criteria = {
    "abbreviation": "Asks what an abbreviation stands for",
    "entity": "Asks about a thing, object, animal, product, or creative work",
    "description": "Asks for a definition, description, reason, or manner",
    "human": "Asks about a person, group, or organisation",
    "location": "Asks about a place",
    "number": "Asks for a number, date, count, or other numeric value",
}
result = model.decide(
    input=media("question.pdf"),
    questions={"answer_type": {
        "type": "choice",
        "instructions": "What kind of answer does this question ask for?",
        "criteria": criteria,
    }},
)
print(result.answers["answer_type"].probabilities)
```

### Try the text experiments

Use one plain text question with the local Gemma model and choice balancing disabled. The first two calls below use the same inference result. The third selects its own scoring path. The temperature applies after the model’s built-in scaling and was chosen for these experiments only.

```python
from mmev import DecisionRequest
from mmev.review import budgeted_review, calibrate_text

request = DecisionRequest(
    input="A request requires two approvals. One is recorded.",
    questions={"allowed": {"type": "noul", "instructions": "Is the request approved?"}},
)
direct = model.predict(request)
scaled = calibrate_text(request, direct, temperature=3.5)
experimental = budgeted_review(model, request, temperature=3.5)
```
