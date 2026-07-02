"""Real, on-device benchmark measurement: cold start vs. warm throughput.

Why cold and warm are recorded separately: engines with a one-time compile
or cache-warming cost (MLX kernel compilation today; Core AI's pipelined
engine is reported to have an even more pronounced version of this) can look
slow in an averaged number while running fast at steady state — the *shape*
is the useful data point, so we never average the first run into the rest.

Everything reported by this module is measured on the machine it runs on.
Device identity is read from the system, never typed by the user.
"""

from __future__ import annotations

import platform
import statistics
import subprocess
import time
from pathlib import Path

#: Fixed default prompt so runs are comparable across machines and models.
DEFAULT_PROMPT = (
    "Explain, in three short paragraphs, why unified memory matters for "
    "running large language models on a laptop, and give one concrete example."
)

DEFAULT_WARM_RUNS = 3
DEFAULT_MAX_TOKENS = 128


class BenchmarkError(RuntimeError):
    """The benchmark could not run to completion."""


def _sysctl(key: str) -> str | None:
    try:
        return subprocess.run(
            ["sysctl", "-n", key], capture_output=True, text=True, check=True, timeout=5
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def device_info() -> dict:
    """Identify this machine: chip, unified memory, OS. Read, not asked."""
    mem = _sysctl("hw.memsize")
    return {
        "chip": _sysctl("machdep.cpu.brand_string"),
        "memory_bytes": int(mem) if mem and mem.isdigit() else None,
        "os": {"name": platform.system(), "version": platform.mac_ver()[0] or None},
        "machine": platform.machine(),
    }


def summarize_warm_runs(runs: list[dict]) -> dict:
    """Aggregate per-run stats into the catalog's warm-state summary.

    Medians (not means) so one hiccup (thermal, background task) doesn't
    skew the headline number; the per-run values are kept alongside so
    nothing is hidden.
    """
    if not runs:
        raise BenchmarkError("no warm runs to summarize")
    return {
        "runs": len(runs),
        "generation_tps_median": statistics.median(r["generation_tps"] for r in runs),
        "prompt_tps_median": statistics.median(r["prompt_tps"] for r in runs),
        "per_run": runs,
    }


def _generate_once(model, tokenizer, prompt_tokens, max_tokens: int) -> dict:
    """One full generation; returns timing stats from mlx-lm's own counters."""
    from mlx_lm import stream_generate
    from mlx_lm.sample_utils import make_sampler

    start = time.perf_counter()
    first_token_at = None
    last = None
    for response in stream_generate(
        model,
        tokenizer,
        prompt=prompt_tokens,
        max_tokens=max_tokens,
        sampler=make_sampler(temp=0.0),  # deterministic: benchmarks must be comparable
    ):
        if first_token_at is None:
            first_token_at = time.perf_counter()
        last = response
    end = time.perf_counter()
    if last is None or first_token_at is None:
        raise BenchmarkError("model produced no tokens")
    return {
        "time_to_first_token_seconds": first_token_at - start,
        "total_seconds": end - start,
        "prompt_tokens": last.prompt_tokens,
        "prompt_tps": last.prompt_tps,
        "generation_tokens": last.generation_tokens,
        "generation_tps": last.generation_tps,
    }


def run_benchmark(
    model_path: Path,
    warm_runs: int = DEFAULT_WARM_RUNS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    prompt: str = DEFAULT_PROMPT,
    on_progress=None,
) -> dict:
    """Measure load time, cold start, warm throughput, and peak memory.

    Returns the ``measurements`` object of a catalog entry. Every value in
    it was measured during this call.
    """
    try:
        import mlx.core as mx
        from mlx_lm import load
    except ImportError as exc:  # pragma: no cover - only on non-Apple platforms
        raise BenchmarkError(
            "mlx-lm is not available; benchmarking requires Apple Silicon."
        ) from exc

    progress = on_progress or (lambda msg: None)

    progress("loading model ...")
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    model, tokenizer = load(str(model_path))
    load_seconds = time.perf_counter() - t0

    prompt_tokens = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], add_generation_prompt=True
    )

    # Cold start: the very first generation after load, kernel compilation
    # and cache warming included. Reported separately, never averaged in.
    progress("cold-start run (includes one-time compile cost) ...")
    cold = _generate_once(model, tokenizer, prompt_tokens, max_tokens)

    warm = []
    for i in range(warm_runs):
        progress(f"warm run {i + 1}/{warm_runs} ...")
        warm.append(_generate_once(model, tokenizer, prompt_tokens, max_tokens))

    peak_memory_bytes = int(mx.get_peak_memory())

    return {
        "prompt": {"text_chars": len(prompt), "tokens": cold["prompt_tokens"]},
        "max_tokens": max_tokens,
        "load_seconds": load_seconds,
        "cold_start": cold,
        "warm": summarize_warm_runs(warm),
        "peak_memory_bytes": peak_memory_bytes,
    }
