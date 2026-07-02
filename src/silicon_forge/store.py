"""Local model store: where pulled models, packages, and the catalog live.

Everything silicon-forge writes stays under one user-owned directory
(default ``~/.silicon-forge``, overridable via ``SILICON_FORGE_HOME``).
Nothing here talks to the network.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

FORGE_HOME_ENV = "SILICON_FORGE_HOME"
MODEL_META_FILENAME = "forge.json"


def forge_home() -> Path:
    """Root directory for all local state (models, packages, catalog)."""
    return Path(os.environ.get(FORGE_HOME_ENV, "~/.silicon-forge")).expanduser()


def models_dir() -> Path:
    return forge_home() / "models"


def packages_dir() -> Path:
    return forge_home() / "packages"


def catalog_path() -> Path:
    return forge_home() / "catalog.json"


def model_dir(slug: str) -> Path:
    return models_dir() / slug


def model_meta_path(slug: str) -> Path:
    return model_dir(slug) / MODEL_META_FILENAME


def read_model_meta(slug: str) -> dict | None:
    """Return the forge.json metadata for a pulled model, or None if absent."""
    path = model_meta_path(slug)
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_model_meta(slug: str, meta: dict) -> Path:
    path = model_meta_path(slug)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def list_pulled_models() -> list[dict]:
    """All models with a valid forge.json, sorted by name."""
    root = models_dir()
    if not root.is_dir():
        return []
    found = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir():
            meta = read_model_meta(entry.name)
            if meta is not None:
                found.append(meta)
    return found
