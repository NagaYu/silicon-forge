"""silicon-forge CLI: pull, bench, serve, package, catalog.

The CLI is a thin layer; all real logic lives in importable modules
(convert, bench, serve, package) so the toolkit is equally usable as a
Python library.
"""

from __future__ import annotations

import click

from silicon_forge import __version__


@click.group()
@click.version_option(version=__version__, prog_name="silicon-forge")
def main() -> None:
    """Pull, convert, quantize, benchmark, serve, and package open-weight
    LLMs for Apple Silicon."""


@main.command()
@click.argument("model")
@click.option(
    "--quant",
    "-q",
    default="4",
    show_default=True,
    help="Quantization bit width (4 or 8), or 'none' to keep full precision.",
)
@click.option(
    "--group-size",
    default=64,
    show_default=True,
    help="Quantization group size (passed to MLX).",
)
@click.option("--force", is_flag=True, help="Re-pull and re-convert even if already present.")
def pull(model: str, quant: str, group_size: int, force: bool) -> None:
    """Fetch MODEL from Hugging Face, convert to MLX, and quantize.

    MODEL is an alias like 'qwen3:0.6b' or a raw Hugging Face repo id
    like 'Qwen/Qwen3-0.6B'.
    """
    from silicon_forge import convert

    try:
        bits = convert.parse_quant(quant)
        resolved = convert.resolve(model)
        quant_desc = f"{bits}-bit" if bits is not None else "full precision (no quantization)"
        click.echo(f"pulling {resolved.name} ({resolved.hf_repo}), {quant_desc} ...")
        if resolved.gated:
            click.echo(
                f"note: {resolved.hf_repo} is gated on Hugging Face — this needs an "
                "accepted license and HF_TOKEN set.",
                err=True,
            )
        pulled = convert.pull(resolved.name, bits=bits, group_size=group_size, force=force)
    except (convert.ModelResolutionError, convert.ConversionError) as exc:
        raise click.ClickException(str(exc)) from exc
    if pulled.already_present:
        click.echo(f"✓ {pulled.name} already pulled at {pulled.path} (use --force to re-convert)")
    else:
        click.echo(f"✓ {pulled.name} ready at {pulled.path}")


@main.command()
@click.argument("model")
@click.option("--runs", default=3, show_default=True, help="Number of warm runs (median reported).")
@click.option("--max-tokens", default=128, show_default=True, help="Tokens generated per run.")
@click.option(
    "--observations",
    default="",
    help="Free-text notes recorded with the entry (quirks, thermals, anything a number can't say).",
)
def bench(model: str, runs: int, max_tokens: int, observations: str) -> None:
    """Benchmark MODEL on this machine and record the result in the catalog.

    Cold start (first generation, one-time compile cost included) and warm
    tokens/sec are measured and recorded separately, plus peak memory.
    """
    from silicon_forge import convert
    from silicon_forge.bench import catalog as cat
    from silicon_forge.bench import runner

    try:
        pulled = convert.find_pulled(model)
    except convert.ModelResolutionError as exc:
        raise click.ClickException(str(exc)) from exc

    device = runner.device_info()
    click.echo(f"benchmarking {pulled.name} on {device['chip']} ({device['os']['version']}) ...")
    try:
        measurements = runner.run_benchmark(
            pulled.path,
            warm_runs=runs,
            max_tokens=max_tokens,
            on_progress=lambda msg: click.echo(f"  {msg}"),
        )
    except runner.BenchmarkError as exc:
        raise click.ClickException(str(exc)) from exc

    entry = cat.new_entry(pulled.meta, device, measurements, observations=observations)
    path = cat.append_entry(entry)

    cold = measurements["cold_start"]
    warm = measurements["warm"]
    click.echo(f"✓ load: {measurements['load_seconds']:.2f}s")
    click.echo(
        f"✓ cold start: first token in {cold['time_to_first_token_seconds']:.2f}s, "
        f"{cold['generation_tps']:.1f} tok/s"
    )
    click.echo(
        f"✓ warm ({warm['runs']} runs): {warm['generation_tps_median']:.1f} tok/s generation, "
        f"{warm['prompt_tps_median']:.1f} tok/s prompt"
    )
    click.echo(f"✓ peak memory: {measurements['peak_memory_bytes'] / 1e9:.2f} GB")
    click.echo(f"recorded in {path}")


@main.command()
@click.argument("model")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=11435, show_default=True)
def serve(model: str, host: str, port: int) -> None:
    """Serve MODEL over a local OpenAI-compatible HTTP API.

    Exposes /v1/chat/completions (streaming and non-streaming) and
    /v1/models, so any OpenAI-compatible client works with zero glue code.
    """
    from silicon_forge import convert
    from silicon_forge.serve import openai_server

    try:
        pulled = convert.find_pulled(model)
    except convert.ModelResolutionError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"loading {pulled.name} ...")
    try:
        server = openai_server.make_server(pulled.path, pulled.name, host, port)
    except OSError as exc:
        raise click.ClickException(f"cannot bind {host}:{port}: {exc}") from exc
    openai_server.serve_forever(server)


@main.command()
@click.argument("model")
@click.option(
    "--target",
    type=click.Choice(["mlx", "core-ai"]),
    required=True,
    help="Deployment target format.",
)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output directory.")
@click.option("--archive", is_flag=True, help="Also write a .tar.gz of the bundle (mlx target).")
def package(model: str, target: str, output: str | None, archive: bool) -> None:
    """Package MODEL for a deployment target.

    --target mlx: portable, self-contained MLX bundle (stable).
    --target core-ai: not yet implemented — prints the verified status of the
    Core AI toolchain and the documented manual path instead of guessed code.
    """
    from pathlib import Path

    from silicon_forge import convert
    from silicon_forge.package import core_ai_bundle, mlx_bundle

    if target == "core-ai":
        try:
            core_ai_bundle.package_core_ai(model, output=output)
        except core_ai_bundle.CoreAINotSupportedError as exc:
            raise click.ClickException(str(exc)) from exc
        return

    try:
        result = mlx_bundle.package_mlx(
            model, output=Path(output) if output else None, archive=archive
        )
    except (convert.ModelResolutionError, mlx_bundle.PackagingError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"✓ MLX bundle at {result.path}")
    if result.archive:
        click.echo(f"✓ archive at {result.archive}")


@main.command()
@click.option("--json", "as_json", is_flag=True, help="Dump the raw data as JSON.")
def catalog(as_json: bool) -> None:
    """List models pulled, benchmarked, and packaged on this machine."""
    import json as jsonlib

    from silicon_forge import store
    from silicon_forge.bench import catalog as cat

    models = store.list_pulled_models()
    try:
        bench_catalog = cat.read_catalog()
    except cat.CatalogError as exc:
        raise click.ClickException(str(exc)) from exc
    packages = (
        sorted(p.name for p in store.packages_dir().iterdir())
        if (store.packages_dir().is_dir())
        else []
    )

    if as_json:
        click.echo(
            jsonlib.dumps(
                {"models": models, "benchmarks": bench_catalog, "packages": packages}, indent=2
            )
        )
        return

    if not models and not bench_catalog["entries"] and not packages:
        click.echo("nothing here yet — start with: silicon-forge pull qwen3:0.6b")
        return

    click.echo(f"models ({store.models_dir()}):")
    for m in models:
        q = m.get("quantization")
        quant = f"{q['bits']}-bit" if q else "full precision"
        click.echo(f"  {m['name']:<24} {quant:<14} from {m['hf_repo']}")
    if not models:
        click.echo("  (none)")

    click.echo(f"\nbenchmarks ({store.catalog_path()}):")
    for e in bench_catalog["entries"]:
        meas = e["measurements"]
        click.echo(
            f"  {e['model']['name']:<24} {e['device'].get('chip', '?'):<14} "
            f"cold {meas['cold_start']['time_to_first_token_seconds']:.2f}s→first token, "
            f"warm {meas['warm']['generation_tps_median']:.1f} tok/s, "
            f"peak {meas['peak_memory_bytes'] / 1e9:.2f} GB"
        )
    if not bench_catalog["entries"]:
        click.echo("  (none)")

    click.echo(f"\npackages ({store.packages_dir()}):")
    for name in packages:
        click.echo(f"  {name}")
    if not packages:
        click.echo("  (none)")


if __name__ == "__main__":
    main()
