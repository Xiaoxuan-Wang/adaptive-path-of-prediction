"""Find and verify the paired inference graphs used by an analysis."""

import hashlib
import json
import os
from pathlib import Path

from .encoding import ENCODING_VERSION, Limits

DEFAULT_MODEL_ID = "note-transformer-1-w8m"
GRAPH_NAMES = ("actor.onnx", "reconstruction.onnx")
TRAINING_NAMES = ("actor.safetensors", "reconstruction.safetensors")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_manifest(directory, *, training=False):
    directory = Path(directory).resolve()
    try:
        manifest = json.loads((directory / "model.json").read_text())
        if manifest["schema_version"] != 1 or manifest["encoding"] != ENCODING_VERSION:
            raise ValueError("Unsupported model format or encoding version.")
        limits = Limits(**manifest["limits"])
        if (
            limits.target_quarters not in (64, 128)
            or not 1 <= limits.stride <= limits.measures
            or not 1 <= limits.notes <= 256
        ):
            raise ValueError("Invalid model limits.")
        for name in GRAPH_NAMES + (TRAINING_NAMES if training else ()):
            asset = directory / name
            if file_sha256(asset) != manifest["files"][name]:
                raise ValueError(f"Checksum mismatch for {asset.name}.")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"Cannot load the paired model from {directory}. {exc}") from exc
    return directory, manifest


def default_model():
    override = os.environ.get("NOTE_APP_MODEL")
    if override:
        return Path(override)
    bundled = Path(__file__).parent / "assets" / DEFAULT_MODEL_ID
    if (bundled / "model.json").is_file():
        return bundled
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "adaptive-path-note" / "models" / DEFAULT_MODEL_ID
