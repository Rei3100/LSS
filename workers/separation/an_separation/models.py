"""Resolve and verify only the model assets a job actually opens."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import tomllib
from typing import Callable

MANIFEST = Path(__file__).with_name("models.toml")


class ModelAssetError(RuntimeError):
    """A registered model asset is missing or differs from its pin."""


class ModelRegistry:
    def __init__(self, directory: Path, manifest: Path = MANIFEST):
        self.directory = directory.resolve()
        data = manifest.read_bytes()
        document = tomllib.loads(data.decode("utf-8"))
        if document["schema"] != 1:
            raise ValueError("Unsupported model manifest schema")
        self.models = document["models"]
        self.sha256 = hashlib.sha256(data).hexdigest()

    def for_job(self, checkpoint: Callable[[], None]):
        return JobModels(self, checkpoint)


class JobModels:
    def __init__(self, registry: ModelRegistry, checkpoint: Callable[[], None]):
        self.registry = registry
        self.checkpoint = checkpoint
        self.used: dict[str, dict] = {}
        self._checked: dict[tuple[str, str], tuple[int, int, int, int]] = {}

    def spec(self, model_id: str) -> dict:
        return self.registry.models[model_id]

    def resolve(self, model_id: str, role: str = "model") -> Path:
        self.checkpoint()
        model = self.spec(model_id)
        if role == "model":
            spec = model
        elif role == "config":
            spec = model["config"]
        else:
            spec = model["assets"][role]
        key = model_id, role
        path = (self.registry.directory / spec["path"]).resolve()
        if not path.is_relative_to(self.registry.directory):
            raise ModelAssetError(f"Model asset escapes --models-dir: {model_id}/{role}")
        expected = spec["sha256"]
        size = spec["size"]
        if not re.fullmatch(r"[a-f0-9]{64}", expected) or type(size) is not int or size <= 0:
            raise ModelAssetError(f"Invalid model pin: {model_id}/{role}")

        def identity():
            st = path.stat()
            return st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino

        try:
            stamp = identity()
            if stamp[0] != size or not path.is_file():
                raise ModelAssetError(f"Model asset has the wrong size: {model_id}/{role}")
            if self._checked.get(key) != stamp:
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    while block := stream.read(4 << 20):
                        self.checkpoint()
                        digest.update(block)
                if digest.hexdigest() != expected or identity() != stamp:
                    raise ModelAssetError(f"Model asset failed SHA-256 verification: {model_id}/{role}")
                self._checked[key] = stamp
        except OSError as exc:
            raise ModelAssetError(f"Cannot read registered asset {model_id}/{role} ({spec['path']})") from exc

        self.used.setdefault(model_id, {})[role] = {
            field: spec[field] for field in ("source_url", "revision", "sha256", "size", "licence")
        }
        return path

    def bundle(self, model_id: str) -> dict[str, Path]:
        return {role: self.resolve(model_id, role) for role in ("model", *self.spec(model_id).get("assets", {}))}
