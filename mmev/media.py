"""Convert inline media into an ordered sequence of text, images and waveforms."""

import base64
import binascii
import io
import math
import threading
from contextlib import closing
from pathlib import Path

import av
import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageOps

from .schema import MAX_BYTES, Block, Media, Text

FORMATS = {
    ".png": ("image", "image/png", "PNG"),
    ".jpg": ("image", "image/jpeg", "JPEG"),
    ".jpeg": ("image", "image/jpeg", "JPEG"),
    ".webp": ("image", "image/webp", "WEBP"),
    ".pdf": ("document", "application/pdf", "pdf"),
    ".wav": ("audio", "audio/wav", "wav"),
    ".mp3": ("audio", "audio/mpeg", "mp3"),
    ".flac": ("audio", "audio/flac", "flac"),
    ".ogg": ("audio", "audio/ogg", "ogg"),
    ".m4a": ("audio", "audio/mp4", "mov"),
    ".mp4": ("video", "video/mp4", "mov"),
    ".mov": ("video", "video/quicktime", "mov"),
    ".webm": ("video", "video/webm", "matroska"),
}
DECODERS = {(kind, mime): fmt for kind, mime, fmt in FORMATS.values()}
DECODERS["audio", "audio/mp3"] = "mp3"
MAX_SECONDS = 30
SAMPLE_RATE = 16_000
MAX_FRAMES = 8
MAX_IMAGES = 12
MAX_PIXELS = 16_000_000
Part = str | Image.Image | np.ndarray
_pdf_lock = threading.Lock()  # PDFium cannot be called concurrently, even on different documents.


def media(path: str | Path) -> Media:
    """Read a local file explicitly on the client. Requests never resolve paths or URLs."""
    path = Path(path)
    if path.suffix.lower() not in FORMATS:
        raise ValueError("Unsupported file extension")
    kind, mime, _ = FORMATS[path.suffix.lower()]
    with path.open("rb") as f:
        data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError("File exceeds 16 MiB")
    return Media(type=kind, mime_type=mime, data=base64.b64encode(data).decode("ascii"))


def _image(data: bytes, fmt: str) -> Image.Image:
    with Image.open(io.BytesIO(data), formats=[fmt]) as image:
        if image.width * image.height > MAX_PIXELS or getattr(image, "is_animated", False):
            raise ValueError("Expected a still image of at most 16 megapixels")
        image.thumbnail((1536, 1536))
        return ImageOps.exif_transpose(image).convert("RGB")


def _pages(data: bytes) -> list[Part]:
    parts = []
    with _pdf_lock, pdfium.PdfDocument(data) as document:
        if not 1 <= len(document) <= 8:
            raise ValueError("Expected a PDF with 1 to 8 pages")
        for i in range(len(document)):
            with closing(document[i]) as page, closing(page.get_textpage()) as text:
                if text.count_chars() > 50_000:
                    raise ValueError("PDF page has too much text")
                size = max(page.get_size())
                if not math.isfinite(size) or size <= 0:
                    raise ValueError("Invalid PDF page dimensions")
                parts.append(f"\nPage {i + 1}\n")
                with closing(page.render(scale=1280 / size)) as bitmap:
                    parts.append(bitmap.to_pil().convert("RGB"))
                parts.append("\n" + text.get_text_bounded() + "\n")
    return parts


def _audio(container: av.container.InputContainer) -> np.ndarray:
    if not container.streams.audio:
        raise ValueError("No audio stream found")
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
    samples = []
    length = 0
    for frame in container.decode(audio=0):
        for chunk in resampler.resample(frame):
            length += chunk.samples
            if length > MAX_SECONDS * SAMPLE_RATE:
                raise ValueError("Audio exceeds 30 seconds")
            samples.append(chunk.to_ndarray()[0])
    samples.extend(chunk.to_ndarray()[0] for chunk in resampler.resample(None))
    if not samples:
        raise ValueError("Empty audio stream")
    waveform = np.concatenate(samples)
    if not SAMPLE_RATE // 10 <= waveform.size <= SAMPLE_RATE * MAX_SECONDS:
        raise ValueError("Expected 0.1 to 30 seconds of audio")
    if not np.isfinite(waveform).all():
        raise ValueError("Invalid audio samples")
    return waveform


def _video(container: av.container.InputContainer) -> list[Part]:
    if not container.streams.video:
        raise ValueError("No video stream found")
    stream = container.streams.video[0]
    if stream.codec_context.width * stream.codec_context.height > MAX_PIXELS:
        raise ValueError("Video frames exceed 16 megapixels")
    # Keep at most two candidate frames per second, even for variable frame rates.
    frames = []
    start = None
    for index, frame in enumerate(container.decode(video=0)):
        if frame.width * frame.height > MAX_PIXELS or index >= 1800:
            raise ValueError("Video exceeds frame limits")
        t = frame.time
        if t is None:
            t = index / float(stream.average_rate or 24)
        if start is None:
            start = t
        t -= start
        if t > MAX_SECONDS:
            raise ValueError("Video exceeds 30 seconds")
        if not frames or t >= frames[-1][0] + 0.5:
            scale = min(1.0, 768 / max(frame.width, frame.height))
            image = frame.to_image(
                width=max(1, round(frame.width * scale)), height=max(1, round(frame.height * scale))
            )
            frames.append((t, image))
    if not frames:
        raise ValueError("Empty video stream")
    parts = []
    for i in np.linspace(0, len(frames) - 1, min(len(frames), MAX_FRAMES), dtype=int):
        t, image = frames[i]
        parts.extend([f"\nVideo frame at {t:.2f}s\n", image])
    return parts


def _decode(block: Media, data: bytes) -> list[Part]:
    fmt = DECODERS.get((block.type, block.mime_type))
    if fmt is None:
        raise ValueError("Unsupported MIME type for this media block")
    if block.type == "image":
        return [_image(data, fmt)]
    if block.type == "document":
        return _pages(data)

    # Select a concrete demuxer. Never allow playlist probing or external I/O.
    def container():
        return av.open(io.BytesIO(data), format=fmt, options={"protocol_whitelist": "pipe"})

    with container() as source:
        if source.duration and source.duration > MAX_SECONDS * av.time_base:
            raise ValueError("Media exceeds 30 seconds")
        if block.type == "audio":
            return [_audio(source)]
        parts = _video(source)
        if source.streams.audio:
            with container() as soundtrack:
                parts.extend(["\nVideo soundtrack\n", _audio(soundtrack)])
        return parts


def decode(blocks: list[Block]) -> list[Part]:
    parts: list[Part] = []
    size = 0
    for block in blocks:
        if isinstance(block, Text):
            parts.append(block.text)
            continue
        try:
            data = base64.b64decode(block.data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("Invalid base64 data") from exc
        size += len(data)
        if size > MAX_BYTES:
            raise ValueError("Combined media exceeds 16 MiB")
        try:
            parts.extend(_decode(block, data))
        except (OSError, av.FFmpegError, pdfium.PdfiumError, Image.DecompressionBombError) as exc:
            raise ValueError(f"Invalid {block.type} data") from exc
        if sum(isinstance(p, Image.Image) for p in parts) > MAX_IMAGES:
            raise ValueError("At most 12 images, PDF pages and sampled frames combined")
        if sum(isinstance(p, np.ndarray) for p in parts) > 4:
            raise ValueError("At most four audio tracks")
    return parts
