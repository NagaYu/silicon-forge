# Changelog

All notable changes to this project will be documented in this file.
Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning: [SemVer](https://semver.org/).

## [0.1.0] - 2026-07-02

### Added
- `silicon-forge pull` — Hugging Face → MLX conversion + quantization (4-bit
  default; 2/3/4/6/8/none), Ollama-style aliases plus raw HF repo ids,
  idempotent atomic pulls into a user-owned local store.
- `silicon-forge bench` — real on-device measurement: load time, cold start
  (recorded separately from warm state, never averaged together), warm
  tokens/sec medians, peak memory; device identity read from the system.
- Local plain-JSON benchmark catalog with a versioned, documented schema
  (`docs/catalog-schema.md`) and a free-text `observations` field. Local only —
  no telemetry, no upload.
- `silicon-forge serve` — OpenAI-compatible `/v1/chat/completions` (streaming
  SSE + non-streaming) and `/v1/models` on the Python standard library.
- `silicon-forge package --target mlx` — portable, self-contained MLX bundles
  (manifest + README; loadable with `mlx_lm.load` alone).
- `silicon-forge package --target core-ai` — explicit, honestly-labeled
  not-yet-implemented path: real toolchain preflight plus the
  research-verified manual pipeline with cited Apple sources (Core AI is
  weeks old; no generic MLX→.aimodel export exists yet).
- `silicon-forge catalog` — human and `--json` views of pulled models,
  benchmarks, and packages.
- Unit suite (no GPU/network needed) + opt-in real integration test
  (`pytest -m integration`), GitHub Actions CI on Apple Silicon runners,
  PyPI trusted-publishing release workflow, curl and protocol-interop
  examples.
