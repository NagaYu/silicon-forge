"""Unit tests for the benchmark catalog: schema read/write, validation,
corruption handling. No MLX, no network."""

import json

import pytest

from silicon_forge import store
from silicon_forge.bench import catalog


def _measurements():
    """A structurally-complete measurements object (values arbitrary — these
    tests exercise schema handling, not measurement)."""
    run = {
        "time_to_first_token_seconds": 0.5,
        "total_seconds": 2.0,
        "prompt_tokens": 40,
        "prompt_tps": 80.0,
        "generation_tokens": 128,
        "generation_tps": 64.0,
    }
    return {
        "prompt": {"text_chars": 100, "tokens": 40},
        "max_tokens": 128,
        "load_seconds": 1.0,
        "cold_start": run,
        "warm": {
            "runs": 1,
            "generation_tps_median": 64.0,
            "prompt_tps_median": 80.0,
            "per_run": [run],
        },
        "peak_memory_bytes": 500_000_000,
    }


def _model_meta():
    return {
        "name": "qwen3:0.6b",
        "hf_repo": "Qwen/Qwen3-0.6B",
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "mlx_lm_version": "0.31.3",
        "mlx_version": "0.31.2",
    }


def _device():
    return {
        "chip": "Apple M2",
        "memory_bytes": 17179869184,
        "os": {"name": "Darwin", "version": "26.5.2"},
        "machine": "arm64",
    }


class TestReadCatalog:
    def test_missing_file_returns_empty_catalog(self):
        cat = catalog.read_catalog()
        assert cat == {"schema_version": catalog.CATALOG_SCHEMA_VERSION, "entries": []}

    def test_corrupt_json_raises_catalog_error(self):
        path = store.catalog_path()
        path.parent.mkdir(parents=True)
        path.write_text("{not json")
        with pytest.raises(catalog.CatalogError, match="not valid JSON"):
            catalog.read_catalog()

    def test_wrong_shape_raises(self):
        path = store.catalog_path()
        path.parent.mkdir(parents=True)
        path.write_text('{"something": "else"}')
        with pytest.raises(catalog.CatalogError, match="does not look like"):
            catalog.read_catalog()

    def test_newer_schema_refused_not_guessed(self):
        path = store.catalog_path()
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"schema_version": 999, "entries": []}))
        with pytest.raises(catalog.CatalogError, match="Upgrade"):
            catalog.read_catalog()


class TestEntryLifecycle:
    def test_new_entry_has_all_required_keys_and_passes_validation(self):
        entry = catalog.new_entry(_model_meta(), _device(), _measurements(), observations="hot day")
        for key in catalog.REQUIRED_ENTRY_KEYS:
            assert key in entry
        assert entry["backend"] == "mlx"
        assert entry["observations"] == "hot day"
        assert entry["model"]["hf_repo"] == "Qwen/Qwen3-0.6B"

    def test_append_creates_plain_json_readable_without_silicon_forge(self):
        entry = catalog.new_entry(_model_meta(), _device(), _measurements())
        path = catalog.append_entry(entry)
        # a third-party consumer: plain json.load, no library helpers
        data = json.loads(path.read_text())
        assert data["schema_version"] == 1
        assert data["entries"][0]["model"]["name"] == "qwen3:0.6b"
        assert data["entries"][0]["measurements"]["warm"]["generation_tps_median"] == 64.0

    def test_append_accumulates(self):
        for _ in range(3):
            catalog.append_entry(catalog.new_entry(_model_meta(), _device(), _measurements()))
        assert len(catalog.read_catalog()["entries"]) == 3

    def test_entries_for_model_filters(self):
        catalog.append_entry(catalog.new_entry(_model_meta(), _device(), _measurements()))
        other = _model_meta() | {"name": "smollm2:135m"}
        catalog.append_entry(catalog.new_entry(other, _device(), _measurements()))
        assert len(catalog.entries_for_model("qwen3:0.6b")) == 1
        assert len(catalog.entries_for_model("nope")) == 0

    def test_validate_rejects_incomplete_entry(self):
        with pytest.raises(ValueError, match="measurements"):
            catalog.validate_entry({"id": "x"})

    def test_ids_are_unique(self):
        e1 = catalog.new_entry(_model_meta(), _device(), _measurements())
        e2 = catalog.new_entry(_model_meta(), _device(), _measurements())
        assert e1["id"] != e2["id"]
