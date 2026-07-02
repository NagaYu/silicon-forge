# Benchmark catalog schema (v1)

The catalog is a **plain JSON file** at `~/.silicon-forge/catalog.json`
(or `$SILICON_FORGE_HOME/catalog.json`). It is local-only: silicon-forge never
uploads it anywhere. It has no silicon-forge-specific encoding — any JSON
parser in any language can consume it, and it is designed to be shareable
as-is (commit it to a repo, paste it into an issue, feed it to a leaderboard).

Every numeric value in a catalog entry was **measured on the recording
machine during a real `silicon-forge bench` run**. There are no estimated,
default, or placeholder numbers, by policy and by construction.

## Top level

```json
{
  "schema_version": 1,
  "entries": [ ... ]
}
```

`schema_version` is bumped on breaking changes; tools should refuse versions
they don't understand rather than guess.

## Entry

| Field | Type | Meaning |
|---|---|---|
| `id` | string (UUID) | Unique id for this run. |
| `created_at` | string (ISO 8601, UTC) | When the run happened. |
| `backend` | string | Inference backend measured. `"mlx"` today; other values (e.g. a future `"core-ai"`) identify other engines. |
| `model` | object | What was measured — see below. |
| `device` | object | Where it was measured — read from the system, never typed by a user. See below. |
| `measurements` | object | The numbers — see below. |
| `observations` | string | Free text. The place for what a number can't capture: thermal throttling mid-run, an engine quirk, a surprising failure mode. Empty string if nothing was noted. |
| `silicon_forge_version` | string | Version of silicon-forge that wrote the entry. |

### `model`

| Field | Type | Meaning |
|---|---|---|
| `name` | string | The name the user pulled (`"qwen3:0.6b"` or a raw HF repo id). |
| `hf_repo` | string | Source Hugging Face repository. |
| `quantization` | object \| null | `{"bits": 4, "group_size": 64, "mode": "affine"}`, or `null` for full precision. |
| `mlx_lm_version` | string \| null | mlx-lm version used for conversion. |
| `mlx_version` | string \| null | mlx version used for conversion. |

### `device`

| Field | Type | Meaning |
|---|---|---|
| `chip` | string \| null | e.g. `"Apple M2"` — from `sysctl machdep.cpu.brand_string`. |
| `memory_bytes` | integer \| null | Unified memory size — from `sysctl hw.memsize`. |
| `os.name` | string | e.g. `"Darwin"`. |
| `os.version` | string \| null | macOS product version, e.g. `"26.5.2"`. |
| `machine` | string | e.g. `"arm64"`. |

### `measurements`

Cold start and warm state are recorded **separately and never averaged
together**. Engines with a one-time compile cost (MLX kernel compilation;
Core AI's pipelined engine reportedly more so) look slow in a blended average
while running fast at steady state — the shape is the data point.

| Field | Type | Meaning |
|---|---|---|
| `prompt.text_chars` | integer | Length of the fixed benchmark prompt. |
| `prompt.tokens` | integer | Prompt length in tokens (after chat template). |
| `max_tokens` | integer | Generation cap per run. |
| `load_seconds` | number | Disk → ready-to-generate model load time. |
| `cold_start` | object | The **first** generation after load, one-time costs included. |
| `warm` | object | Steady-state runs after the cold one. |
| `peak_memory_bytes` | integer | Peak memory across the whole benchmark (`mlx.core.get_peak_memory()`). |

`cold_start` and each element of `warm.per_run`:

| Field | Type | Meaning |
|---|---|---|
| `time_to_first_token_seconds` | number | Prompt processing + first token. |
| `total_seconds` | number | Whole generation wall time. |
| `prompt_tokens` / `prompt_tps` | integer / number | Prompt size and prompt-processing speed. |
| `generation_tokens` / `generation_tps` | integer / number | Tokens generated and generation speed. |

`warm` additionally has:

| Field | Type | Meaning |
|---|---|---|
| `runs` | integer | Number of warm runs. |
| `generation_tps_median` | number | Median warm generation speed (median, not mean, so a single hiccup doesn't skew it). |
| `prompt_tps_median` | number | Median warm prompt-processing speed. |
| `per_run` | array | The raw per-run values — nothing is hidden behind the summary. |

## Example

A real entry produced on an Apple M2 looks like:

```json
{
  "id": "6a7c1f3e-…",
  "created_at": "2026-07-02T07:01:12.412Z",
  "backend": "mlx",
  "model": {
    "name": "smollm2:135m",
    "hf_repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
    "mlx_lm_version": "0.31.3",
    "mlx_version": "0.31.2"
  },
  "device": {
    "chip": "Apple M2",
    "memory_bytes": 17179869184,
    "os": {"name": "Darwin", "version": "26.5.2"},
    "machine": "arm64"
  },
  "measurements": { "…": "see field tables above" },
  "observations": "",
  "silicon_forge_version": "0.1.0"
}
```
