# Multimodal browser evaluation

[Run the local playground](../../README.md#compact-playground) · [Measured outputs](media.json) · [Text transfer results](../transfer-v4/README.md)

The compact localhost playground uses three small on-device models. It fetches static code, weights and optional examples. User files stay in the browser. The local Gemma server is separate and accepts custom typed questions across multiple input blocks.

| Browser path | What runs | Scope |
| --- | --- | --- |
| Images, video and PDFs | [TinyCLIP](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/tree/a2a8c6eaa2549ad66eb7c31b85022bf58273a26c) matches visual embeddings to the user's descriptions | The model uses a 224-pixel center crop. Scores are relative to the options. One visual decision pools normalized embeddings across images, rendered pages and sampled video frames. PDF rendering does not perform OCR. |
| Audio | [YAMNet](https://huggingface.co/mydubber-org/yamnet-onnx/tree/fc1697c7001385c7aead5a7411cf0474a4812a5d) and an MMev ten-way readout | A separate prediction for each clip. No open-set rejection. Speech, music and silence still get one of the ten labels. |
| Text and JSON | One of three [shortened BGE classifiers](../v0.4.0/README.md) | English text up to 254 wordpieces. A JSON file is classified as a text serialization. |

## Sound classification

**79 of 80** held-out ESC-10 fold 5 recordings were correct in Chrome through the file picker. The Python ONNX run also scored 79/80. Each fold contains eight examples per class. We check source separation and the SHA-256 digest of all 400 clips. The mean and standard deviation of 1,024-channel frame embeddings feed a ridge classifier. Calibration uses out-of-fold scores on folds 1–4. The final readout fits those four folds and never fits fold 5. The same public fold has appeared in previous releases, so one extra correct answer over the prior Gemma result is exploratory.

## Format coverage

We exercised 31 distinct file fixtures through both the browser and Python decoders. They cover the input families in the [Google Decisions API media table](https://aistudio.google.com/docs/decisions-api#media). These tests verify decoding and real predictions for the tested encodings. One file per format does not characterize all codecs or establish general model quality.

| Input | Fixtures |
| --- | --- |
| Image | PNG, JPEG, WebP, HEIC, HEIF, BMP, GIF, TIFF |
| Video | MP4, MPEG, MOV, AVI, WebM, WMV, FLV, 3GP |
| Sound | WAV, MPEG audio (MP3), AIFF, AAC, Ogg, FLAC, M4A, Opus, audio-only WebM, raw L16, A-law and μ-law |
| Document and text | PDF, UTF-8 text, JSON |

The image and document fixtures encode the same public-domain Chelsea photograph from scikit-image. The video fixtures are one-second transcodes of the still. We separately exercised the moving MDN flower example. The audio fixtures transcode ESC-10 sample 5-203128-A-0. Every visual fixture selected the cat description from four alternatives. Every sound fixture selected dog. The two business news snippets selected Business. A separate mixed upload exercised an image, a PDF, a video and an audio clip in one run.

The browser accepts up to four media files totalling 32 MiB. It reads the primary image, up to eight PDF pages, and up to eight frames within the first 30 seconds of video. It omits embedded soundtracks. Audio is resampled to mono 16 kHz with a 30-second limit. Raw L16 defaults to 16 kHz big-endian mono. A-law and μ-law default to 8 kHz mono. The UI offers a rate selector. The [local server](../../README.md#http) uses different limits and also reads the video soundtrack and PDF text.

## Reproduce

The [browser test](../../benchmarks/browser_media.py) uses an installed copy of Chrome. It checks the mobile controls, downloads two public samples from the playground, generates the fixtures in a temporary folder, decodes them in Python and exercises the file picker and Run button. Pass `--esc-cache` to include the 80 held-out recordings. Omit it to run the format checks alone.

```sh
python -m pip install -e '.[serve]' playwright imageio-ffmpeg
mmev playground
# In another terminal with this environment activated
python benchmarks/browser_media.py --esc-cache .cache/bench
```

The [model export](../../benchmarks/export_media.py) takes a directory with `tinyclip/` containing the linked checkpoint, config and tokenizer, and `yamnet/` containing the pinned ONNX file. It uses the ESC-10 benchmark cache.

```sh
python -m pip install -e . onnx onnxruntime
python benchmarks/export_media.py --source models --cache .cache/bench --out runs/media
```

The [release](https://github.com/codelikeabhi/MMev/releases/tag/v0.5.0) includes the inference bundle. The [local launcher](../../mmev/local_playground.py) verifies its SHA-256 and serves the app and model files together. Open **Credits** on localhost or see `media/credits.txt` inside the bundle for model provenance, samples, FFmpeg, HEIC, PDF.js and the WebAssembly runtime.
