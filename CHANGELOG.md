# Release history

## [0.6.0](https://github.com/codelikeabhi/MMev/releases/tag/v0.6.0) · 2026-12-20

### Multimodal Checkpoints and Benchmarks

- Load a complete MMev checkpoint with `MMev.from_pretrained` or a pinned Hugging Face revision with `MMev.from_hub`. The loader verifies the decision layer, processor, tokenizer and backbone against the manifest.
- Train [v4 Core](results/flagship-v4/README.md) from v3 Core and verify the document classifier on 280 additional PDFs. Compare direct scoring, text review and temperature scaling on separate reasoning panels.
- Evaluate [the experimental v3 checkpoint](results/flagship-v3/README.md) on images, rendered documents and wildlife recordings. Ask supported reworded audio questions or check a named PDF percentage with an explicit calculation trace.
- Compare [v2 on 1,426 decisions](results/flagship-v2/README.md) across image, video, audio, text and PDF inputs.
- Compare MMev and local Kev against [published Jev, Kev and Google scores](results/competitors/README.md) on the same public JevBench data.

### Playground and Evaluation

- Choose from the CPU and GPUs PyTorch detects on your machine. Switch profiles on smaller screens and see how the active model runs in the playground header.
- Open `mmev playground` on a PDF and JSON decision. Save, configure and switch local model profiles without restarting. The optional browser models now load at `/compact/` on demand. The fixed-model API still uses `mmev serve`.
- Compare [wildlife classifiers on 150 new observers](results/wildlife/README.md). With identical training clips, grouping Perch species scores improved accuracy from 77.3% to 87.3%. Use `fit-audio --sound-model perch --label-groups` to supply your own groups.
- Select how many Gemma audio layers to run with `mmev fit-audio --select-depth`, or train a classifier on Perch or YAMNet embeddings with `--sound-model`. [Tested on 780 external recordings](results/audio-transfer/README.md), including a second set of speakers and wildlife observers.
- Compare [862 external decisions](results/zero-shot/README.md) by source, format and option order. On a separate month of USGS events, reading one field per file improved hemisphere matching from 50/100 to 100/100.
- Try nine examples in the full playground, change a question, omit a file or compare distributions with `POST /v1/compare`. [Check all 40 extensions](results/packed/README.md) and measure packed versus separate passes.

- Run both playgrounds on localhost with `mmev playground`. GitHub Pages deployment has been retired.
- Add opt-in policy translation for the local Qwen MLX scorer. Compare rule decisions and fallbacks on [transfer-v4 and decision-v2](results/transfer-v4/README.md), including calibration, distinct inputs and paired uncertainty.
- Test how explicit tool requirements affect the next action on Kev’s When2Call sample.

## [0.5.0](https://github.com/codelikeabhi/MMev/releases/tag/v0.5.0) · 2026-12-19

- Run image, video, audio, PDF and text decisions in the browser. Try sample files, edit visual descriptions, inspect results as JSON or upload several media files together.
- Use consistent SVG icons and labeled controls in both playgrounds. Extend Python media support to HEIF, raw audio, WebM audio and additional video containers.
- Check [31 file fixtures and 80 held-out recordings](results/v0.5.0/README.md) and [compare MMev with Kev and Jev](results/transfer-v4/README.md) on the transfer-v4 development suite. The separate test report includes a Qwen MLX scorer and a calendar calculation experiment.

## [0.4.0](https://github.com/codelikeabhi/MMev/releases/tag/v0.4.0) · 2026-12-19

- Learn a stopping layer for a repeated text decision, fit a calibrated readout and load the shortened encoder.
- Try the [on-device playground](README.md#compact-playground) or open the local multimodal UI with `mmev serve`.
- Reproduce [three external test runs](results/v0.4.0/README.md) with 78,100 test examples, paired uncertainty and a 600-prediction browser check.

## [0.3.0](https://github.com/codelikeabhi/MMev/releases/tag/v0.3.0) · 2026-12-19

- Fit a compact specialist on frozen embeddings. The audio path runs three Gemma encoder blocks and skips language decoding.
- Compare the original classifier with an experimental noise-augmented variant, or fit your own using `--noise-augment`.
- Evaluate every letter position for choice questions with `--balance-choices`. Packed requests split when needed and count repeated context.
- Reproduce the [ESC-10 and VisualDecisionBench experiments](results/v0.3.0/README.md), including controls, confidence metrics and regressions.
- Check the package and examples on Linux with Python 3.11 and 3.13. Existing decision scoring remains the default.

## [0.2.0](https://github.com/codelikeabhi/MMev/commit/d6e5fa644bafac5df251bc2b1f67b8deaabd9adf)

- Added portable Transformers and custom scorer support, local model discovery, and regression checks on matched examples.
- Compared Gemma and Qwen on 384 public questions. On JevBench Hard the two systems each made 49 accepted errors, with 24 newly accepted errors after the switch.

## [0.1.0](https://github.com/codelikeabhi/MMev/commit/5198273fede3dcc7c515d35ee913c2d1e2813efe)

- Introduced packed Gemma scoring, typed answers, multimodal preprocessing, local serving, readout training and public benchmark adapters.
