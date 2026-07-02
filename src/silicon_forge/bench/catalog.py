"""The local benchmark catalog: a plain, versioned JSON file the user owns.

Design rules (non-negotiable):

- **Plain JSON, documented schema** (see ``docs/catalog-schema.md``): anyone
  can read it with any JSON parser; nothing here assumes a specific consumer.
- **Measured values only**: entries are appended by the bench runner from
  real measurements. There is no code path that writes estimated or default
  numbers.
- **Local only**: the catalog never leaves the machine unless the user
  copies it somewhere themselves. No telemetry, no upload.
"""

from __future__ import annotations

import datetime
import json
import uuid
from pathlib import Path

from silicon_forge import __version__, store

CATALOG_SCHEMA_VERSION = 1

#: Keys every entry must carry. Kept small on purpose — this is the public
#: contract third-party consumers can rely on.
REQUIRED_ENTRY_KEYS = (
    "id",
    "created_at",
    "backend",
    "model",
    "device",
    "measurements",
    "observations",
    "silicon_forge_version",
)


class CatalogError(RuntimeError):
    """The catalog file exists but cannot be used (corrupt / wrong schema)."""


def _empty_catalog() -> dict:
    return {"schema_version": CATALOG_SCHEMA_VERSION, "entries": []}


def read_catalog(path: Path | None = None) -> dict:
    """Read the catalog, returning an empty one if the file doesn't exist yet."""
    path = path or store.catalog_path()
    if not path.is_file():
        return _empty_catalog()
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise CatalogError(f"catalog at {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or "entries" not in data:
        raise CatalogError(f"catalog at {path} does not look like a silicon-forge catalog")
    if data.get("schema_version", 0) > CATALOG_SCHEMA_VERSION:
        raise CatalogError(
            f"catalog at {path} uses schema_version {data['schema_version']}, "
            f"newer than this silicon-forge understands ({CATALOG_SCHEMA_VERSION}). "
            "Upgrade silicon-forge."
        )
    return data


def validate_entry(entry: dict) -> None:
    """Raise ValueError if an entry is missing required fields.

    Intentionally shallow: the schema doc is the source of truth; this only
    guards against silicon-forge itself writing malformed entries.
    """
    missing = [k for k in REQUIRED_ENTRY_KEYS if k not in entry]
    if missing:
        raise ValueError(f"catalog entry missing required keys: {', '.join(missing)}")


def new_entry(
    model_meta: dict,
    device: dict,
    measurements: dict,
    observations: str = "",
    backend: str = "mlx",
) -> dict:
    """Assemble a catalog entry from real measurement output.

    ``measurements`` must come from the bench runner — this function never
    fills in numbers itself.
    """
    entry = {
        "id": str(uuid.uuid4()),
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "backend": backend,
        "model": {
            "name": model_meta.get("name"),
            "hf_repo": model_meta.get("hf_repo"),
            "quantization": model_meta.get("quantization"),
            "mlx_lm_version": model_meta.get("mlx_lm_version"),
            "mlx_version": model_meta.get("mlx_version"),
        },
        "device": device,
        "measurements": measurements,
        "observations": observations,
        "silicon_forge_version": __version__,
    }
    validate_entry(entry)
    return entry


def append_entry(entry: dict, path: Path | None = None) -> Path:
    """Validate and append an entry, creating the catalog file if needed."""
    validate_entry(entry)
    path = path or store.catalog_path()
    catalog = read_catalog(path)
    catalog["schema_version"] = CATALOG_SCHEMA_VERSION
    catalog["entries"].append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(catalog, f, indent=2)
        f.write("\n")
    tmp.replace(path)
    return path


def entries_for_model(name: str, path: Path | None = None) -> list[dict]:
    """All bench entries for a model name, oldest first."""
    catalog = read_catalog(path)
    return [e for e in catalog["entries"] if e.get("model", {}).get("name") == name]
