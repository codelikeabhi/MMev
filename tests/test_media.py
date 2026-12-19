import base64
import wave

import av
import numpy as np
import pytest
from PIL import Image

from mmev import MMev, Noul, Text, media
from mmev.media import decode
from mmev.schema import Media


def test_mixed_request(tmp_path, model):
    png, pdf, wav = (tmp_path / f"test.{ext}" for ext in ["png", "pdf", "wav"])
    image = Image.new("RGB", (100, 85), "blue")
    image.save(png)
    image.save(pdf)
    with wave.open(str(wav), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(bytes(8000 * 4))
    parts = [Text(type="text", text="blue"), media(png), media(pdf), media(wav)]
    decoded = decode(parts)
    assert sum(isinstance(p, Image.Image) for p in decoded) == 2
    assert decoded[-1].shape == (16000,)
    result = model.decide(input=parts, questions={"blue": Noul(instructions="Is it blue?")})
    counts = {item.modality: item.tokens for item in result.usage.input_tokens_by_modality}
    assert set(counts) == {"text", "audio", "image"}
    assert sum(counts.values()) == result.usage.total_tokens
    assert 0 <= result.answers["blue"].noul <= 1


def test_video_and_soundtrack(tmp_path):
    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=4)
        video.codec_context.width = video.codec_context.height = 64
        video.codec_context.pix_fmt = "yuv420p"
        audio = out.add_stream("aac", rate=16000)
        audio.codec_context.layout = "mono"
        for i in range(20):
            frame = av.VideoFrame.from_image(Image.new("RGB", (64, 64), (10 * i, 0, 0)))
            out.mux(video.encode(frame))
            samples = np.zeros((1, 4000), dtype=np.float32)
            sound = av.AudioFrame.from_ndarray(samples, format="fltp", layout="mono")
            sound.sample_rate = 16000
            out.mux(audio.encode(sound))
        out.mux(video.encode())
        out.mux(audio.encode())
    parts = decode([media(path)])
    frames = [item for item in parts if isinstance(item, Image.Image)]
    assert len(frames) == 8
    assert frames[0].getpixel((0, 0))[0] < frames[-1].getpixel((0, 0))[0]
    assert isinstance(parts[-1], np.ndarray)
    assert 79000 <= len(parts[-1]) < 82000
    engine = MMev.from_scorer("silent", lambda parts, q: {}, modalities=["video"])
    with pytest.raises(ValueError, match="soundtrack"):
        engine.decide(input=media(path), questions={"q": Noul(instructions="Is it red?")})


@pytest.mark.parametrize(
    "kind,mime",
    [
        ("image", "image/jpeg"),
        ("image", "audio/wav"),
        ("document", "application/pdf"),
        ("video", "video/mp4"),
        ("audio", "audio/wav"),
    ],
)
def test_invalid_media(kind, mime):
    data = base64.b64encode(b"invalid media").decode()
    with pytest.raises(ValueError):
        decode([Media(type=kind, mime_type=mime, data=data)])


def test_reject_corrupt_base64():
    with pytest.raises(ValueError, match="base64"):
        decode([Media(type="audio", mime_type="audio/wav", data="!!!")])


@pytest.mark.parametrize("fmt", ["bmp", "gif", "tiff", "heic", "heif"])
def test_additional_image_types(tmp_path, fmt):
    import pillow_heif

    pillow_heif.register_heif_opener()
    path = tmp_path / ("still." + fmt)
    Image.new("RGB", (44, 32), "blue").save(
        path, format="HEIF" if fmt.startswith("h") else fmt.upper()
    )
    (image,) = decode([media(path)])
    assert image.size == (44, 32)


@pytest.mark.parametrize(("ext", "rate"), [("l16", 16000), ("mulaw", 8000), ("alaw", 8000)])
def test_raw_audio(tmp_path, ext, rate):
    path = tmp_path / ("voice." + ext)
    path.write_bytes(bytes(rate * (2 if ext == "l16" else 1)))
    (audio,) = decode([media(path)])
    assert audio.shape == (16000,)


def test_document_text_file(tmp_path):
    path = tmp_path / "note.json"
    path.write_text('{"ticket": 12}')
    assert decode([media(path)]) == ['{"ticket": 12}']


def test_documented_media_types():
    from mmev.media import DECODERS

    for kind, subtypes in [
        ("image", "png jpeg webp heic heif gif bmp tiff"),
        ("audio", "wav mp3 mpeg aiff aac ogg flac m4a opus webm l16 alaw mulaw"),
        ("video", "mp4 mpeg mov avi webm wmv x-flv 3gpp"),
    ]:
        for fmt in subtypes.split():
            assert (kind, f"{kind}/{fmt}") in DECODERS
