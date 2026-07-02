# Contributing to silicon-forge

Thanks for your interest! This project aims to stay small, honest, and useful on its own.

## Development setup

```bash
git clone https://github.com/nagaoyuta/silicon-forge
cd silicon-forge
uv sync            # installs the package + dev group into .venv
uv run pytest      # fast, offline unit tests
uv run ruff check . && uv run ruff format --check .
```

## Tests

There are two tiers:

- **Unit tests** (default): run everywhere, no GPU, no network, no model weights.
  `uv run pytest` runs only these (the `integration` marker is excluded by default
  in `pyproject.toml`).
- **Integration tests**: `uv run pytest -m integration` downloads a genuinely small
  open-weight model and runs the real `pull → bench → serve` pipeline. Requires
  Apple Silicon and network access.

**CI honesty note:** GitHub's `macos-latest` runners are Apple Silicon (arm64), so unit
tests and linting run in CI on real macOS. However, the runners' virtualized GPUs make
Metal-backed model inference unreliable and benchmark numbers meaningless, so the
integration suite is **not** run in CI — it is expected to be run on a real M-series
machine before each release. If you touch `convert`, `bench`, or `serve`, please run
`uv run pytest -m integration` locally and say so in your PR.

## Dependency policy

Every runtime dependency must be justified. Current list:

- `mlx-lm` (MIT, Apple) — the conversion/quantization/generation engine. This is the
  project's foundation; it transitively provides `mlx`, `huggingface_hub`, and
  `transformers`. Depending on Apple's own framework for an Apple-Silicon tool is the
  point, not a liability.
- `click` (BSD) — CLI framework. Chosen over `typer` because it is one dependency
  instead of several.

Everything else is standard library on purpose — including the OpenAI-compatible HTTP
server (`http.server`), system introspection (`sysctl` via `subprocess`, `platform`),
and the JSON catalog. Please don't add a web framework, an HTTP client, or a database
without opening an issue first.

## Project rules (non-negotiable)

- **Standalone**: silicon-forge must never import or special-case any sibling project
  (`webgpu-radar`, `local-first-llm`, …). Integration happens only through open
  protocols (the OpenAI-compatible API) and open formats (the plain-JSON catalog).
- **No fabricated data**: benchmark values are measured or absent. Never commit
  placeholder numbers, and never present unverified Core AI API details as working code.
- **No telemetry**: the only network calls are the ones the user explicitly triggers
  (Hugging Face downloads, serving locally).

## Style

`ruff` is the source of truth (`uv run ruff check . && uv run ruff format .`).
Line length 100, Python ≥ 3.10.
