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
def bench(model: str) -> None:
    """Benchmark MODEL on this machine and record the result in the catalog."""
    raise click.ClickException("'bench' is not implemented yet (phase 2 of initial development).")


@main.command()
@click.argument("model")
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=11435, show_default=True)
def serve(model: str, host: str, port: int) -> None:
    """Serve MODEL over a local OpenAI-compatible HTTP API."""
    raise click.ClickException("'serve' is not implemented yet (phase 3 of initial development).")


@main.command()
@click.argument("model")
@click.option(
    "--target",
    type=click.Choice(["mlx", "core-ai"]),
    required=True,
    help="Deployment target format.",
)
@click.option("--output", "-o", type=click.Path(), default=None, help="Output directory.")
def package(model: str, target: str, output: str | None) -> None:
    """Package MODEL for a deployment target."""
    raise click.ClickException(
        "'package' is not implemented yet (phases 4a/4b of initial development)."
    )


@main.command()
def catalog() -> None:
    """List models pulled, benchmarked, and packaged on this machine."""
    raise click.ClickException("'catalog' is not implemented yet (phase 2 of initial development).")


if __name__ == "__main__":
    main()
