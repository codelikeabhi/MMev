"""Local model profiles for the interactive playground only."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

import torch
from pydantic import BaseModel, ConfigDict, Field

from .audio_depth import load_audio
from .model import MMev


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=80)
    path: str = Field(default="", max_length=4096)
    audio_head: str = Field(default="", max_length=4096)
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    backend: Literal["auto", "gemma", "transformers"] = "auto"
    balance_choices: bool = False


class Change(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["load", "unload", "forget"]
    generation: str
    profile: Profile | None = None


DEFAULT = Profile(name="Gemma 4 E2B IT")


def local_path(value):
    return Path(value).expanduser().resolve()


def validate_profile(profile):
    if not profile.name.isprintable():
        raise ValueError("Use a printable model name.")
    if profile.name == DEFAULT.name and (profile.path or profile.audio_head):
        raise ValueError("Choose a different name for your local model.")
    if not profile.path and not profile.audio_head and profile.name != DEFAULT.name:
        raise ValueError("Enter the local checkpoint folder.")
    if profile.path:
        path = local_path(profile.path)
        if not path.is_dir():
            raise ValueError("Checkpoint folder not found. Paste the path on the server computer.")
        if not profile.audio_head and (
            not (path / "config.json").is_file()
            or not any(
                (path / f).is_file() for f in ("model.safetensors", "model.safetensors.index.json")
            )
        ):
            raise ValueError(
                "Choose a Transformers folder with config.json and safetensors weights."
            )
        profile.path = str(path)
    if profile.audio_head:
        head = local_path(profile.audio_head)
        if not head.is_file() or head.suffix != ".safetensors":
            raise ValueError("Choose an MMev audio classifier ending in .safetensors.")
        if profile.backend != "auto" or profile.balance_choices:
            raise ValueError("Audio classifiers use automatic backend selection and fixed options.")
        profile.audio_head = str(head)
    if profile.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Select Automatic or CPU.")
    if profile.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("Apple Metal is unavailable. Select Automatic or CPU.")


class ModelLibrary:
    """Switch under the same lock as scoring. Retain at most one resident model."""

    def __init__(self, cache, paths=(), offline=False):
        self.file = cache / "profiles.json"
        self.offline = offline
        self.active = None
        self.model = None
        self.generation = uuid4().hex
        self.profiles = {DEFAULT.name: DEFAULT}
        self.preferred = DEFAULT.name
        if self.file.is_file():
            for item in json.loads(self.file.read_text(encoding="utf-8")):
                saved = Profile.model_validate(item)
                self.profiles[saved.name] = saved
        for index, path in enumerate(paths):
            folder = local_path(path)
            name = next(
                (
                    p.name
                    for p in self.profiles.values()
                    if p.path == str(folder) and not p.audio_head
                ),
                None,
            )
            if not name:
                name = folder.name
                suffix = 1
                while name in self.profiles:
                    suffix += 1
                    name = f"{folder.name} ({suffix})"
                self.profiles[name] = Profile(name=name, path=str(folder))
            if index == 0:
                self.preferred = name

    def describe(self):
        return dict(
            profiles=list(self.profiles.values()),
            active=self.active,
            preferred=self.preferred,
            generation=self.generation,
            offline=self.offline,
        )

    def save(self, profiles):
        self.file.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=self.file.parent) as tmp:
            file = Path(tmp) / "profiles.json"
            file.write_text(
                json.dumps([p.model_dump() for p in profiles.values()], indent=2) + "\n",
                encoding="utf-8",
            )
            file.chmod(0o600)
            file.replace(self.file)
        self.profiles = profiles

    def load(self, profile):
        settings = dict(
            model_path=profile.path or None, device=profile.device, offline=self.offline
        )
        if profile.audio_head:
            return load_audio(profile.audio_head, **settings)
        return MMev(backend=profile.backend, balance_choices=profile.balance_choices, **settings)

    def unload(self):
        self.model = None
        self.active = None
        self.generation = uuid4().hex
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    def change(self, change):
        if change.action == "unload":
            self.unload()
            return
        profile = change.profile
        if profile is None:
            raise ValueError("Choose a model first.")
        if change.action == "forget":
            if profile.name in (DEFAULT.name, self.active) or profile.name not in self.profiles:
                raise ValueError("Only inactive local profiles can be removed.")
            self.save({n: p for n, p in self.profiles.items() if n != profile.name})
            if self.preferred == profile.name:
                self.preferred = DEFAULT.name
            self.generation = uuid4().hex
            return
        validate_profile(profile)
        previous = self.profiles.get(self.active)
        if previous == profile:
            return
        self.unload()
        try:
            self.model = self.load(profile)
            self.save({**self.profiles, profile.name: profile})
            self.active = profile.name
        except Exception:
            # Handle native and third-party loader errors without exposing local paths.
            self.model = None
        if self.model is None:
            gc.collect()
            if previous is not None:
                try:
                    self.model = self.load(previous)
                    self.active = previous.name
                except Exception:
                    self.model = None
            raise ValueError(
                "Could not load the model. Check compatibility, local weights, device memory and offline settings."
            )
