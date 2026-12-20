# MMev Multimodal E2B v3

V3 improved object recognition on 600 additional CIFAR-10 test images, from 524 to **557 correct**. Two separate changes improved the wildlife and auction results. One recognizes more ways to ask an existing audio question. The other calculates a comparison using native PDF text when the user opts in.

![Paired changes in object recognition, rendered documents, wildlife, and PDF calculations](transfer.svg)

## Which Configuration to Use

**V3 Core** includes the image classifier and retains v2's document projection. Both configurations support the new audio routing and optional PDF calculations. We chose Core after reviewing both panels. The visual results below describe the **full research configuration** with all four probes. Core's selection is a response to these findings and requires independent confirmation.

We verified Core's 31 tensors against v2 and the full v3 checkpoint. On a separate engineering replay of 30 images and 24 rendered documents from the new panel, Core reproduced the full v3 image probabilities and v2 document probabilities on all 70 questions. We also checked the audio router on 30 recordings and a native PDF in the playground. These checks confirm the configuration. They do not add accuracy samples.

On the [earlier v2 panel](earlier.json), the full configuration improved recognition from **175/200 to 187/200** images. The rendered PDF result fell from **207/320 to 202/320**. SST-5 accounted for six fewer correct answers, TREC added one and AG News was unchanged. This inconsistency is why document probes require an explicit flag. These regression examples are excluded from the new panel.

## What the Checkpoint Learned

V3 keeps the v2 backbone, shared projection and audio classifiers frozen. Four [ridge classifiers](../../mmev/vision.py) add a correction to option logits from the same forward pass. The object and news classifiers use mean and standard deviation across Gemma vision tokens. The review and question-type classifiers also use the question's final hidden state. We selected the combinations on development data and fitted a separate temperature on small calibration sets. Only complete ordered schemas seen in fitting activate a correction. Other schemas retain the v2 path. These results do not establish general-purpose document reasoning.

| Matched input | v2 | v3 | Corrected | New errors | Paired gain, 95% interval in points |
|---|---:|---:|---:|---:|---:|
| CIFAR-10 | 524/600 | **557/600** | 35 | 2 | +3.67 to +7.50 |
| AG News as PDF | 202/240 | 202/240 | 0 | 0 | 0 to 0 |
| SST-5 as PDF | 32/80 | 36/80 | 11 | 7 | −5.00 to +15.00 |
| TREC as PDF | 55/80 | 59/80 | 5 | 1 | −1.25 to +11.25 |
| **All rendered PDFs** | **289/400** | **297/400** | **16** | **8** | **−0.50 to +4.25** |

The rendered-document gain is inconclusive. Only 218 of 400 document questions matched a probe, including 58 of 240 AG News questions. All 600 image questions matched. Multiclass Brier scores improved from 0.202 to 0.131 for images and from 0.509 to 0.480 for rendered documents. Lower is better. Image confidence still ran high. See [scores and checkpoint identities](visual.json).

We fitted on 1,000 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) training images and 128 rendered training examples per document family. We held out the next 60 test images per class by [fixed hash rank](../../benchmarks/fresh_vision.py) after the 50 previously used. All 240 rendered documents came from the clean [Kev decision-v2 development partition](https://github.com/jaredpalmer/kev/blob/9709e57a8e373ed96dead4e0d4ac6e9695f5624c/evals/decision-v2/development.jsonl). These groups were outside the flagship fitting, selection, calibration and previous visual panels. We found zero exact decoded pixel overlaps with the visual development data. The rendered documents share one layout. The backbone's pretraining exposure is unknown.

Each request was sent to both local checkpoints. We resumed an interrupted run after memory pressure and verified checkpoint identities and ordered request hashes. Intervals use 10,000 paired bootstrap samples, resampling whole files within each source. The three AG News questions stay together. These are source-specific estimates with no correction for multiple comparisons.

## Wildlife and Reworded Audio

We asked “What type of animal made this call?” with generic answer IDs and descriptions for amphibians, birds and insects. On 120 recordings from 90 distinct [ESC-50](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6) sources outside ESC-10, the old v2 runtime always selected birds. The current runtime routed the question to the existing classifier trained on iNaturalist.

| Recording | v2 runtime | v3 runtime |
|---|---:|---:|
| Frogs | 0/40 | 26/40 |
| Chirping birds | 40/40 | 32/40 |
| Crickets | 0/40 | 25/40 |
| **Total** | **40/120** | **83/120** |

The 95% interval on the gain is +23.8 to +47.6 points after resampling complete source recordings. Only 3/120 predictions reached 90% confidence. This tests **routing and transfer to different recordings**. The audio weights did not change. Installing the new runtime also extends a v2 checkpoint. The parser accepts supported English paraphrases, remapped complete vocabularies and affirmative questions about individual classes. It defers unsupported tasks to the general model. The classifier assumes one dominant in-vocabulary class.

We separately ran 570 earlier recordings through the live API. All 2,280 paraphrased or relabeled choices and 5,070 binary probabilities matched their canonical distributions. These repetitions measure consistency. They add no independent accuracy examples. [Transfer results](wildlife.json) · [Live consistency checks](audio.json) · [Recording credits and terms for noncommercial evaluation](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE).

## Arithmetic on Real PDFs

With **Calculate PDF Percentages** enabled, MMev runs the model and independently checks whether a quoted field, unique percentage and explicit threshold can be recovered. A supported comparison uses decimal arithmetic. The response keeps the underlying model probability in `calculation.model_noul`. Other questions retain their original answer.

| PDF group | Model only | Calculated | Combined correct |
|---|---:|---:|---:|
| US high rate, yield or margin | 24/43 | 43/43 | 43/43 |
| UK conventional auctions | 17/31 | 31/31 | 31/31 |
| UK index-linked auctions | 7/7 | 0/7 | 7/7 |
| **Additional reports** | **48/81** | **74/81** | **81/81** |
| Earlier US percentage task | 30/60 | 60/60 | 60/60 |

All 74 extracted values matched the reference, for **91.4% coverage** on the additional sample. The seven unsupported layouts all had the same negative answer. A constant “no” would also get those seven right. The calculator did not trigger on 342 unsupported controls. The earlier 60 reports influenced development and are shown separately. [Detailed counts](percentages.json) · [Selection, pinned documents and field labels](../../benchmarks/numeric_audit.py).

US labels came from [TreasuryDirect's structured feed](https://www.treasurydirect.gov/TA_WS/securities/auctioned?format=json). UK yields were transcribed from the printed table columns of [Debt Management Office reports](https://www.dmo.gov.uk/publications/) using Poppler, independently of PDFium extraction. The evidence covers specific fields and layouts. A PDF text layer can disagree with the visible page. Check the extracted field and units before acting. This is unsuitable for unattended financial decisions.

## Reproduce

Use the [local checkpoint instructions](../../README.md#local-multimodal-checkpoints) and a shared private benchmark data cache. Prepare the v2 evaluation data first. The commands below compare v2 on port 8012 with the **full** v3 configuration on port 8013. Add `--earlier` to both visual captures and the visual comparison with new output paths to regenerate the regression panel. Run one server at a time if memory is limited. Each capture writes a new private directory. Only aggregate results belong in Git.

```sh
python benchmarks/flagship_v3.py --experimental-documents --model-path checkpoints/MMev-Multimodal-E2B-v2 --output checkpoints/MMev-Multimodal-E2B-v3
python benchmarks/visual_transfer.py --port 8012 --output runs/visual-v2
python benchmarks/visual_transfer.py --port 8013 --output runs/visual-v3
python benchmarks/visual_transfer.py --compare runs/visual-v2 runs/visual-v3 --output runs/visual.json
python benchmarks/audio_intent_audit.py --data .cache/flagship-data --port 8013 --out runs/audio.json
python benchmarks/numeric_audit.py --root .cache/flagship-data --port 8013 --summary runs/percentages.json
```

For the exact old audio baseline, serve v2 using source revision `d14c9417aaa6502b268570a93ca36e13801b205f` in a separate environment on port 8012. Run the following clients from the current checkout. The 120 recordings stay in the private cache.

```sh
python benchmarks/audio_transfer_intent.py --cache .cache/esc50 --port 8012 --out runs/old.json
python benchmarks/audio_transfer_intent.py --cache .cache/esc50 --port 8013 --out runs/new.json
python benchmarks/audio_transfer_intent.py --cache .cache/esc50 --compare runs/old.json runs/new.json --out runs/wildlife.json
python benchmarks/transfer_figure.py runs
```

The [JevBench comparison](../competitors/README.md) uses only published measurements for Jev and Google. No multimodal head-to-head result is implied. Physical full-checkpoint tests ran on Apple silicon with Metal. Other devices and operating systems remain unverified.
