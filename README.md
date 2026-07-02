# silicon-forge

**Pull an open-weight LLM. Get it converted, quantized, benchmarked, served, and packaged for Apple Silicon — in one CLI.**

```bash
silicon-forge pull qwen3:0.6b        # fetch from Hugging Face, convert to MLX, quantize (4-bit default)
silicon-forge bench qwen3:0.6b       # measure cold-start, warm tok/s, peak memory — on YOUR machine
silicon-forge serve qwen3:0.6b       # local OpenAI-compatible API, usable by any OpenAI client
silicon-forge package qwen3:0.6b --target mlx      # portable, self-contained MLX bundle
silicon-forge package qwen3:0.6b --target core-ai  # Core AI bundle (best-effort; see below)
silicon-forge catalog                # what you've pulled, benchmarked, packaged
```

> **Status: v0.1.0 (in development).** The MLX pipeline (`pull` / `bench` / `serve` /
> `package --target mlx`) is the stable core. Core AI (announced at WWDC 2026, still in
> developer beta) is an optional, honestly-labeled best-effort target.

## Why

Apple's recommended path for bringing large open models on-device is: prepare and quantize
with [MLX](https://github.com/ml-explore/mlx), then deploy through Core AI. The open-weight
ecosystem (Qwen, Llama, Mistral, Gemma, …) moves fast, but wiring a model into that pipeline
today means hand-rolling conversion, quantization, benchmarking, and packaging yourself.

`silicon-forge` is that missing tool: what Ollama is for llama.cpp-style local serving,
this aims to be for the MLX → Core AI pipeline — with a local, plain-JSON **benchmark
catalog** of what your hardware actually measured as its empirical core.

## Install

```bash
uv tool install silicon-forge   # or: pip install silicon-forge
```

Requires Apple Silicon (M-series) and Python ≥ 3.10.

## The benchmark catalog

Every `bench` run appends a record to a local JSON file you own (`~/.silicon-forge/catalog.json`):
model, quantization, MLX version, chip / OS / unified memory (read from the system, never typed
by hand), **cold-start time and warm tokens/sec recorded separately**, peak memory, and a
free-text `observations` field for the quirks a single number can't capture.

No telemetry. No upload. No server. Share it yourself if and when you want to.

Schema documentation: [docs/catalog-schema.md](docs/catalog-schema.md) *(written alongside Phase 2)*.

## Interoperability

`silicon-forge serve` speaks the standard OpenAI API (`/v1/chat/completions`, `/v1/models`),
so anything that can talk to an OpenAI-compatible endpoint — `curl`, LiteLLM, LangChain,
[local-first-llm](../local-first-llm)'s generic backend — works with zero glue code.
That's the integration story: a shared open protocol, not a dependency.

## Prior art & credits

- **[mlx-lm](https://github.com/ml-explore/mlx-lm)** — the foundation this project builds on
  for conversion, quantization, and generation. A dependency, credited prominently, not a competitor.
- **[Ollama](https://ollama.com)** — the UX inspiration; `pull`/`serve` by model name
  intentionally echoes it. Ollama focuses on local chat serving; it has no Core AI or
  app-shippable-bundle story.
- **[coremltools](https://github.com/apple/coremltools)** — Apple's PyTorch → Core ML converter;
  no by-model-name CLI, no benchmark catalog, no Core AI target.
- **[apple-silicon-llm-bench](https://github.com/john-rocky/apple-silicon-llm-bench)** — the
  closest prior art for Core AI benchmarking on real hardware, and a valuable pipeline-shape
  reference. That project is a benchmark comparison; this one is a pull/convert/serve/catalog toolkit.

## License

MIT
