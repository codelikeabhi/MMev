"""Portable, local packed checkpoints. Only model files are copied, never a working directory."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .schema import ModelId

MANIFEST = "mmev.json"
HEAD = "decision.safetensors"
BACKBONE_FILES = (
    "model.safetensors",
    "config.json",
    "chat_template.jinja",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def packed_format(head):
    if head.probes:
        return "mmev-packed-v3"
    return "mmev-packed-v2" if head.active is not None or head.exits else "mmev-packed-v1"


class PackedCheckpoint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    format: Literal["mmev-packed-v1", "mmev-packed-v2", "mmev-packed-v3"]
    name: ModelId
    backbone: ModelId
    revision: str = Field(min_length=1, max_length=128)
    files: dict[str, str]

    @model_validator(mode="after")
    def check_files(self):
        if set(self.files) != {*BACKBONE_FILES, HEAD}:
            raise ValueError("Incomplete MMev checkpoint file list")
        return self

    @classmethod
    def read(cls, path):
        if not (path / MANIFEST).is_file():
            raise ValueError("Missing mmev.json for a trained checkpoint")
        bundle = cls.model_validate_json((path / MANIFEST).read_bytes())
        for filename, digest in bundle.files.items():
            file = path / filename
            if not file.is_file() or sha256(file) != digest:
                raise ValueError(f"MMev checkpoint checksum mismatch for {filename}")
        return bundle


def export_checkpoint(source: Path, output: Path, head, *, name, backbone, revision):
    """Copy an unsharded Gemma model and bind the head to a stable backbone identity."""
    from safetensors.torch import save_file

    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if head.metadata["backend"] != "gemma":
        raise ValueError("A packed Gemma decision head is required")
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "model"
        folder.mkdir()
        for filename in BACKBONE_FILES:
            shutil.copyfile(source / filename, folder / filename)
        metadata = dict(head.metadata, backbone=backbone, revision=revision)
        save_file(head.state_dict(), str(folder / HEAD), metadata=metadata)
        bundle = PackedCheckpoint(
            format=packed_format(head),
            name=name,
            backbone=backbone,
            revision=revision,
            files={k: sha256(folder / k) for k in (*BACKBONE_FILES, HEAD)},
        )
        (folder / MANIFEST).write_text(bundle.model_dump_json(indent=2) + "\n", encoding="utf-8")
        folder.rename(output)
    return bundle
