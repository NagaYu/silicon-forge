"""Hugging Face → MLX conversion and quantization: the ``pull`` step.

Built directly on Apple's `mlx-lm <https://github.com/ml-explore/mlx-lm>`_
(verified against mlx-lm 0.31.x: ``convert(hf_path, mlx_path, quantize,
q_group_size, q_bits, q_mode, ...)``). The import is deferred so that this
module — and the whole test suite — loads on machines where MLX is not
installable.

Network access happens only here, and only because the user asked to pull.
"""

from __future__ import annotations

import datetime
import importlib.metadata
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from silicon_forge import __version__, store

MODEL_META_SCHEMA_VERSION = 1

#: Quantization bit widths MLX's affine quantization actually supports.
SUPPORTED_QUANT_BITS = (2, 3, 4, 6, 8)
DEFAULT_QUANT_BITS = 4
DEFAULT_GROUP_SIZE = 64


class ModelResolutionError(ValueError):
    """The model name could not be resolved to a Hugging Face repo."""


class ConversionError(RuntimeError):
    """Download or MLX conversion failed."""


#: Ollama-style aliases → Hugging Face repos. Only models verified to exist
#: under these exact repo ids. ``gated=True`` means Hugging Face requires
#: accepting the model license and a ``HF_TOKEN`` before download.
@dataclass(frozen=True)
class AliasTarget:
    hf_repo: str
    gated: bool = False


ALIASES: dict[str, dict[str, AliasTarget]] = {
    "qwen3": {
        "0.6b": AliasTarget("Qwen/Qwen3-0.6B"),
        "1.7b": AliasTarget("Qwen/Qwen3-1.7B"),
        "4b": AliasTarget("Qwen/Qwen3-4B"),
        "8b": AliasTarget("Qwen/Qwen3-8B"),
    },
    "qwen2.5": {
        "0.5b": AliasTarget("Qwen/Qwen2.5-0.5B-Instruct"),
        "1.5b": AliasTarget("Qwen/Qwen2.5-1.5B-Instruct"),
        "3b": AliasTarget("Qwen/Qwen2.5-3B-Instruct"),
        "7b": AliasTarget("Qwen/Qwen2.5-7B-Instruct"),
    },
    "llama3.2": {
        "1b": AliasTarget("meta-llama/Llama-3.2-1B-Instruct", gated=True),
        "3b": AliasTarget("meta-llama/Llama-3.2-3B-Instruct", gated=True),
    },
    "llama3.1": {
        "8b": AliasTarget("meta-llama/Llama-3.1-8B-Instruct", gated=True),
    },
    "gemma3": {
        "1b": AliasTarget("google/gemma-3-1b-it", gated=True),
        "4b": AliasTarget("google/gemma-3-4b-it", gated=True),
    },
    "mistral": {
        "7b": AliasTarget("mistralai/Mistral-7B-Instruct-v0.3"),
    },
    "smollm2": {
        "135m": AliasTarget("HuggingFaceTB/SmolLM2-135M-Instruct"),
        "360m": AliasTarget("HuggingFaceTB/SmolLM2-360M-Instruct"),
        "1.7b": AliasTarget("HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    },
    "phi4-mini": {
        "3.8b": AliasTarget("microsoft/Phi-4-mini-instruct"),
    },
}


@dataclass(frozen=True)
class ResolvedModel:
    """A user-supplied model name resolved to a concrete Hugging Face repo."""

    name: str  # canonical user-facing name ('qwen3:0.6b' or 'Org/Repo')
    hf_repo: str
    slug: str  # filesystem-safe directory name
    gated: bool = False


@dataclass(frozen=True)
class PulledModel:
    """Result of a pull: a converted, ready-to-load MLX model on disk."""

    name: str
    slug: str
    path: Path
    meta: dict
    already_present: bool = False


def slugify(name: str) -> str:
    """Filesystem-safe, collision-resistant directory name for a model.

    'qwen3:0.6b' → 'qwen3-0.6b'; 'Qwen/Qwen3-0.6B' → 'qwen--qwen3-0.6b'
    (the double dash keeps raw repo ids from colliding with alias slugs).
    """
    slug = name.lower().replace("/", "--").replace(":", "-")
    slug = re.sub(r"[^a-z0-9._-]+", "-", slug).strip("-.")
    if not slug:
        raise ModelResolutionError(f"cannot derive a directory name from {name!r}")
    return slug


def resolve(name: str) -> ResolvedModel:
    """Resolve an alias ('qwen3:0.6b') or raw HF repo id ('Org/Repo')."""
    name = name.strip()
    if not name:
        raise ModelResolutionError("model name is empty")

    if "/" in name:  # raw Hugging Face repo id, passed through as-is
        return ResolvedModel(name=name, hf_repo=name, slug=slugify(name))

    family, _, tag = name.lower().partition(":")
    sizes = ALIASES.get(family)
    if sizes is None:
        known = ", ".join(sorted(ALIASES))
        raise ModelResolutionError(
            f"unknown model alias {family!r}. Known aliases: {known}. "
            "Any Hugging Face repo id (e.g. 'Qwen/Qwen3-0.6B') also works."
        )
    if not tag:
        if len(sizes) == 1:
            tag = next(iter(sizes))
        else:
            options = ", ".join(f"{family}:{t}" for t in sizes)
            raise ModelResolutionError(f"{family!r} needs a size tag. Available: {options}")
    target = sizes.get(tag)
    if target is None:
        options = ", ".join(f"{family}:{t}" for t in sizes)
        raise ModelResolutionError(f"unknown size {tag!r} for {family!r}. Available: {options}")
    canonical = f"{family}:{tag}"
    return ResolvedModel(
        name=canonical, hf_repo=target.hf_repo, slug=slugify(canonical), gated=target.gated
    )


def parse_quant(value: str | int | None) -> int | None:
    """Parse a --quant value: a supported bit width, or None for full precision."""
    if value is None:
        return None
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("none", "off", "fp16", "bf16", "full"):
            return None
        try:
            value = int(lowered)
        except ValueError:
            raise ModelResolutionError(
                f"invalid quantization {value!r}: use one of "
                f"{', '.join(map(str, SUPPORTED_QUANT_BITS))}, or 'none'"
            ) from None
    if value not in SUPPORTED_QUANT_BITS:
        raise ModelResolutionError(
            f"unsupported quantization bit width {value}: MLX supports "
            f"{', '.join(map(str, SUPPORTED_QUANT_BITS))}"
        )
    return value


def _package_version(dist: str) -> str | None:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run_mlx_convert(hf_repo: str, mlx_path: Path, bits: int | None, group_size: int) -> None:
    """Thin seam around mlx_lm.convert (patchable in unit tests)."""
    try:
        from mlx_lm import convert as mlx_convert
    except ImportError as exc:  # pragma: no cover - only on non-Apple platforms
        raise ConversionError(
            "mlx-lm is not available. silicon-forge's conversion pipeline requires "
            "Apple Silicon with the 'mlx' and 'mlx-lm' packages installed."
        ) from exc

    kwargs: dict = {"hf_path": hf_repo, "mlx_path": str(mlx_path)}
    if bits is not None:
        kwargs.update(quantize=True, q_bits=bits, q_group_size=group_size)
    mlx_convert(**kwargs)


def pull(
    name: str,
    bits: int | None = DEFAULT_QUANT_BITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    force: bool = False,
) -> PulledModel:
    """Fetch, convert, and quantize a model into the local store.

    Idempotent: if the model is already pulled (and ``force`` is not set),
    returns the existing entry without touching the network.
    """
    resolved = resolve(name)
    dest = store.model_dir(resolved.slug)

    existing = store.read_model_meta(resolved.slug)
    if existing is not None and not force:
        return PulledModel(
            name=resolved.name,
            slug=resolved.slug,
            path=dest,
            meta=existing,
            already_present=True,
        )

    # A directory without forge.json is a leftover from an interrupted pull.
    if dest.exists():
        shutil.rmtree(dest)

    # Convert into a temp sibling, then rename, so a crash never leaves a
    # half-converted directory that looks like a pulled model.
    tmp = store.models_dir() / f".tmp-{resolved.slug}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.parent.mkdir(parents=True, exist_ok=True)

    try:
        _run_mlx_convert(resolved.hf_repo, tmp, bits, group_size)
    except ConversionError:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    except Exception as exc:
        shutil.rmtree(tmp, ignore_errors=True)
        hint = ""
        if resolved.gated:
            hint = (
                f" Note: {resolved.hf_repo} is a gated repo — accept its license on "
                "huggingface.co and set HF_TOKEN before pulling."
            )
        raise ConversionError(f"conversion of {resolved.hf_repo} failed: {exc}{hint}") from exc

    tmp.rename(dest)

    meta = {
        "schema_version": MODEL_META_SCHEMA_VERSION,
        "name": resolved.name,
        "slug": resolved.slug,
        "hf_repo": resolved.hf_repo,
        "quantization": (
            {"bits": bits, "group_size": group_size, "mode": "affine"} if bits is not None else None
        ),
        "mlx_lm_version": _package_version("mlx-lm"),
        "mlx_version": _package_version("mlx"),
        "silicon_forge_version": __version__,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    store.write_model_meta(resolved.slug, meta)

    return PulledModel(
        name=resolved.name, slug=resolved.slug, path=dest, meta=meta, already_present=False
    )


def find_pulled(name: str) -> PulledModel:
    """Look up an already-pulled model by name (for bench/serve/package)."""
    resolved = resolve(name)
    meta = store.read_model_meta(resolved.slug)
    if meta is None:
        raise ModelResolutionError(
            f"{resolved.name!r} has not been pulled yet. Run: silicon-forge pull {resolved.name}"
        )
    return PulledModel(
        name=resolved.name,
        slug=resolved.slug,
        path=store.model_dir(resolved.slug),
        meta=meta,
        already_present=True,
    )
