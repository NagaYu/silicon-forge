"""Real end-to-end integration test: pull → bench → serve with actual weights.

Opt-in via ``pytest -m integration`` (excluded by default). Requires Apple
Silicon and network access on first run; the Hugging Face cache makes
subsequent runs cheap. Uses the smallest reasonable open-weight model
(SmolLM2-135M, ~100 MB quantized).

Why this exists: the unit suite proves shapes and logic with fakes; this
proves the pipeline against reality — real download, real MLX conversion,
real generation, real HTTP.
"""

import json
import threading
import urllib.request

import pytest

from silicon_forge import convert
from silicon_forge.bench import catalog, runner

pytestmark = pytest.mark.integration

MODEL = "smollm2:135m"


@pytest.fixture(scope="module")
def real_forge_home(tmp_path_factory):
    """Module-scoped isolated store (the autouse per-test fixture still
    applies per-test; this pins one home for the whole chain)."""
    return tmp_path_factory.mktemp("integration-forge-home")


@pytest.fixture(autouse=True)
def forge_home(real_forge_home, monkeypatch):  # overrides conftest's per-test home
    from silicon_forge import store

    monkeypatch.setenv(store.FORGE_HOME_ENV, str(real_forge_home))
    return real_forge_home


def test_full_pipeline_pull_bench_serve():
    # --- pull: real download + conversion -------------------------------
    pulled = convert.pull(MODEL)
    assert (pulled.path / "config.json").is_file()
    assert any(pulled.path.glob("*.safetensors"))

    # --- bench: real measurement, real catalog entry --------------------
    measurements = runner.run_benchmark(pulled.path, warm_runs=1, max_tokens=16)
    assert measurements["cold_start"]["generation_tokens"] > 0
    assert measurements["warm"]["generation_tps_median"] > 0
    assert measurements["peak_memory_bytes"] > 0

    entry = catalog.new_entry(pulled.meta, runner.device_info(), measurements)
    path = catalog.append_entry(entry)
    assert json.loads(path.read_text())["entries"][0]["device"]["chip"]

    # --- serve: real model behind the real HTTP server ------------------
    from silicon_forge.serve import openai_server

    server = openai_server.make_server(pulled.path, pulled.name, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": MODEL,
                    "messages": [{"role": "user", "content": "Say hi."}],
                    "max_tokens": 8,
                    "temperature": 0,
                }
            ).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.load(resp)
        assert data["object"] == "chat.completion"
        assert data["choices"][0]["message"]["content"]  # real generated text
        assert data["usage"]["completion_tokens"] > 0
    finally:
        server.shutdown()
        server.server_close()
