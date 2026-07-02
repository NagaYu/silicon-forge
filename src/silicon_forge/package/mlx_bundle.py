"""Portable MLX bundle packaging — the stable deployment target.

A bundle is a self-contained directory: converted weights + tokenizer +
a ``bundle.json`` manifest + a README explaining how to load it. It has no
dependency on silicon-forge at load time — ``mlx_lm.load(<bundle dir>)`` is
the whole story, which is exactly what makes it portable.
"""

from __future__ import annotations

import datetime
import json
import shutil
import tarfile
from dataclasses import dataclass
from pathlib import Path

from silicon_forge import __version__, store

BUNDLE_SCHEMA_VERSION = 1

#: Model-store bookkeeping that must not leak into a distributable bundle.
_EXCLUDED_FILES = {store.MODEL_META_FILENAME}


class PackagingError(RuntimeError):
    """The bundle could not be created."""


@dataclass(frozen=True)
class BundleResult:
    path: Path
    archive: Path | None


def _bundle_readme(meta: dict) -> str:
    quant = meta.get("quantization")
    quant_desc = (
        f"{quant['bits']}-bit (group size {quant['group_size']}, {quant['mode']})"
        if quant
        else "full precision"
    )
    return f"""# {meta.get("name", "model")} — portable MLX bundle

Converted from [`{meta.get("hf_repo")}`](https://huggingface.co/{meta.get("hf_repo")})
({quant_desc}) with mlx-lm {meta.get("mlx_lm_version")} via silicon-forge.

## Use it

```python
from mlx_lm import load, generate

model, tokenizer = load("{meta.get("slug", "this-directory")}")
prompt = tokenizer.apply_chat_template(
    [{{"role": "user", "content": "Hello!"}}], add_generation_prompt=True
)
print(generate(model, tokenizer, prompt=prompt, max_tokens=100))
```

Requires Apple Silicon and `pip install mlx-lm` — nothing else. This bundle
does not depend on silicon-forge.

The original model's license (see its Hugging Face page above) applies to
the weights in this bundle.
"""


def package_mlx(name: str, output: Path | None = None, archive: bool = False) -> BundleResult:
    """Package a pulled model into a portable MLX bundle directory.

    ``output`` defaults to ``<store>/packages/<slug>-mlx``. With ``archive``,
    a ``.tar.gz`` of the bundle is written next to it as well.
    """
    from silicon_forge import convert  # local import to avoid a cycle

    pulled = convert.find_pulled(name)

    dest = output or (store.packages_dir() / f"{pulled.slug}-mlx")
    dest = Path(dest)
    if dest.exists() and any(dest.iterdir()):
        raise PackagingError(f"output directory {dest} already exists and is not empty")
    dest.mkdir(parents=True, exist_ok=True)

    copied = []
    for item in sorted(pulled.path.iterdir()):
        if item.name in _EXCLUDED_FILES:
            continue
        if item.is_dir():
            shutil.copytree(item, dest / item.name)
        else:
            shutil.copy2(item, dest / item.name)
        copied.append(item.name)
    if not copied:
        shutil.rmtree(dest)
        raise PackagingError(f"{pulled.name} has no files to package")

    manifest = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "kind": "mlx-bundle",
        "model": {
            "name": pulled.meta.get("name"),
            "hf_repo": pulled.meta.get("hf_repo"),
            "quantization": pulled.meta.get("quantization"),
            "mlx_lm_version": pulled.meta.get("mlx_lm_version"),
            "mlx_version": pulled.meta.get("mlx_version"),
        },
        "files": copied,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "created_by": f"silicon-forge {__version__}",
        "load_with": "mlx_lm.load(<this directory>)",
    }
    (dest / "bundle.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (dest / "README.md").write_text(_bundle_readme(pulled.meta), encoding="utf-8")

    archive_path = None
    if archive:
        archive_path = dest.with_suffix(".tar.gz")
        with tarfile.open(archive_path, "w:gz") as tar:
            tar.add(dest, arcname=dest.name)

    return BundleResult(path=dest, archive=archive_path)
