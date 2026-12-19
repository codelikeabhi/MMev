# Do the same questions work across file types?

**40 of 40 extensions** loaded, previewed and returned four answers in the local full playground in Chrome. The [browser log](browser.json) records the question preset and preview element for each upload. When Chrome cannot display an encoding directly, the local decoder supplies a rendered image, individual video frames or WAV audio.

This measures whether a file works end to end. For accuracy on external examples, see the [multimodal benchmark](../zero-shot/README.md).

| Preset | Extensions exercised |
| --- | --- |
| Image | BMP, GIF, HEIC, HEIF, JPEG, JPG, PNG, TIF, TIFF, WebP |
| Audio | AAC, AIF, AIFF, A-law, FLAC, L16, M4A, MP3, MU-law, OGG, Opus, U-law, WAV, WebA |
| Video | 3GP, 3GPP, AVI, FLV, MOV, MP4, MPEG, MPG, WebM, WMV |
| Document | PDF |
| Text and records | CSV, JSON, JSONL, MD, TXT |

## One read or four?

We attached a forward hook to the Gemma 4 E2B IT backbone on Apple MPS. Each example had four questions. We counted calls and tokens first with all four questions packed together, then with each question run independently on the same files.

| Packaged example | Packed tokens | Separate tokens | Same winners |
| --- | ---: | ---: | ---: |
| Photo | 277 | 682 | 4/4 |
| Dog recording | 279 | 681 | 4/4 |
| Flower video | 1,347 | 4,956 | 4/4 |
| Invoice | 449 | 1,313 | 4/4 |
| Support message | 184 | 313 | 4/4 |
| JSON payment | 218 | 398 | 4/4 |
| CSV inventory | 208 | 370 | 4/4 |
| Invoice and payment | 528 | 1,551 | 4/4 |
| **Total** | **3,490** | **10,264** | **32/32** |

Packing reduced 32 passes to eight and input tokens by 66%. This counts tokens, without estimating a latency or cost reduction. The largest probability change was 4.95 percentage points on video. Rotating the first choice changed the winning option on the support message. The other questions in each example kept identical probabilities.

On the broader set of 40 encoded fixtures, 157 of 160 winners agreed across packed and separate runs. One question each changed on `.mulaw`, `.ulaw` and `.webm`. The largest probability change was 26.77 points on WebM. These fixtures reuse source material, including a repeated still for video encoding. A successful example cannot guarantee every codec, duration or document layout. The packaged examples were edited during development and have no held-out accuracy claim.

[Per-file checks, question probabilities and omitted-file results](checks.json) · [Source files and credits](../../mmev/playground/samples/credits.txt) · [Separate October file-matching test](../zero-shot/README.md#a-file-comparison-that-changed-the-result)

## Reproduce

Install Chrome, then run these commands from a checkout.

```sh
python -m pip install -e '.[serve]' imageio-ffmpeg playwright
python benchmarks/multimodal.py --out runs/packed.json
mmev serve
```

With the server running, use a second terminal in the same environment.

```sh
python benchmarks/workspace.py --out runs/browser.json
```

For an interactive check, select **Mixed files** in [the playground](http://127.0.0.1:8009/), then open **Checks → Packed vs separate**. Try omitting the invoice or the payment. The model can still choose a balance even when the information needed to calculate it is missing.
