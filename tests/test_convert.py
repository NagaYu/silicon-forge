"""Unit tests for convert.py: name resolution, quant parsing, and the pull
flow with the MLX conversion step stubbed out. No network, no GPU, no weights."""

import json

import pytest

from silicon_forge import convert, store


class TestResolve:
    def test_alias_with_tag(self):
        r = convert.resolve("qwen3:0.6b")
        assert r.hf_repo == "Qwen/Qwen3-0.6B"
        assert r.name == "qwen3:0.6b"
        assert r.slug == "qwen3-0.6b"
        assert not r.gated

    def test_alias_is_case_insensitive(self):
        assert convert.resolve("QWEN3:0.6B").hf_repo == "Qwen/Qwen3-0.6B"

    def test_raw_hf_repo_passthrough(self):
        r = convert.resolve("Qwen/Qwen3-0.6B")
        assert r.hf_repo == "Qwen/Qwen3-0.6B"
        assert r.slug == "qwen--qwen3-0.6b"

    def test_repo_and_alias_slugs_do_not_collide(self):
        assert convert.resolve("qwen3:0.6b").slug != convert.resolve("Qwen/Qwen3-0.6B").slug

    def test_gated_alias_flagged(self):
        assert convert.resolve("llama3.2:1b").gated

    def test_unknown_family_lists_known_aliases(self):
        with pytest.raises(convert.ModelResolutionError, match="qwen3"):
            convert.resolve("nonexistent:1b")

    def test_missing_tag_with_multiple_sizes_lists_options(self):
        with pytest.raises(convert.ModelResolutionError, match="qwen3:0.6b"):
            convert.resolve("qwen3")

    def test_missing_tag_with_single_size_resolves(self):
        assert convert.resolve("mistral").hf_repo == "mistralai/Mistral-7B-Instruct-v0.3"

    def test_unknown_tag_lists_options(self):
        with pytest.raises(convert.ModelResolutionError, match="Available"):
            convert.resolve("qwen3:99b")

    def test_empty_name_rejected(self):
        with pytest.raises(convert.ModelResolutionError):
            convert.resolve("  ")


class TestParseQuant:
    @pytest.mark.parametrize("raw,expected", [("4", 4), ("8", 8), (4, 4), ("2", 2)])
    def test_valid_bits(self, raw, expected):
        assert convert.parse_quant(raw) == expected

    @pytest.mark.parametrize("raw", ["none", "NONE", "off", "fp16", None])
    def test_full_precision_spellings(self, raw):
        assert convert.parse_quant(raw) is None

    @pytest.mark.parametrize("raw", ["5", "16", "banana", 7])
    def test_invalid_rejected(self, raw):
        with pytest.raises(convert.ModelResolutionError):
            convert.parse_quant(raw)


@pytest.fixture
def fake_mlx_convert(monkeypatch):
    """Replace the mlx-lm conversion seam with one that writes fake weights."""
    calls = []

    def fake(hf_repo, mlx_path, bits, group_size):
        calls.append({"hf_repo": hf_repo, "bits": bits, "group_size": group_size})
        mlx_path.mkdir(parents=True)
        (mlx_path / "model.safetensors").write_bytes(b"\0" * 16)
        (mlx_path / "config.json").write_text("{}")

    monkeypatch.setattr(convert, "_run_mlx_convert", fake)
    return calls


class TestPull:
    def test_pull_writes_model_and_meta(self, fake_mlx_convert):
        pulled = convert.pull("qwen3:0.6b")
        assert not pulled.already_present
        assert (pulled.path / "model.safetensors").is_file()
        meta = json.loads((pulled.path / store.MODEL_META_FILENAME).read_text())
        assert meta["name"] == "qwen3:0.6b"
        assert meta["hf_repo"] == "Qwen/Qwen3-0.6B"
        assert meta["quantization"] == {"bits": 4, "group_size": 64, "mode": "affine"}
        assert meta["schema_version"] == convert.MODEL_META_SCHEMA_VERSION
        assert meta["created_at"]  # present; value is machine-dependent
        assert fake_mlx_convert == [{"hf_repo": "Qwen/Qwen3-0.6B", "bits": 4, "group_size": 64}]

    def test_pull_full_precision_records_null_quant(self, fake_mlx_convert):
        pulled = convert.pull("qwen3:0.6b", bits=None)
        assert pulled.meta["quantization"] is None

    def test_pull_is_idempotent(self, fake_mlx_convert):
        convert.pull("qwen3:0.6b")
        again = convert.pull("qwen3:0.6b")
        assert again.already_present
        assert len(fake_mlx_convert) == 1  # no second conversion

    def test_force_reconverts(self, fake_mlx_convert):
        convert.pull("qwen3:0.6b")
        again = convert.pull("qwen3:0.6b", force=True)
        assert not again.already_present
        assert len(fake_mlx_convert) == 2

    def test_failed_conversion_leaves_no_debris(self, monkeypatch):
        def boom(hf_repo, mlx_path, bits, group_size):
            mlx_path.mkdir(parents=True)  # simulate partial output
            raise RuntimeError("download interrupted")

        monkeypatch.setattr(convert, "_run_mlx_convert", boom)
        with pytest.raises(convert.ConversionError, match="download interrupted"):
            convert.pull("qwen3:0.6b")
        assert store.read_model_meta("qwen3-0.6b") is None
        assert not store.model_dir("qwen3-0.6b").exists()
        assert not (store.models_dir() / ".tmp-qwen3-0.6b").exists()

    def test_gated_failure_mentions_token(self, monkeypatch):
        def denied(hf_repo, mlx_path, bits, group_size):
            raise RuntimeError("401 Client Error")

        monkeypatch.setattr(convert, "_run_mlx_convert", denied)
        with pytest.raises(convert.ConversionError, match="HF_TOKEN"):
            convert.pull("llama3.2:1b")

    def test_interrupted_dir_without_meta_is_replaced(self, fake_mlx_convert):
        debris = store.model_dir("qwen3-0.6b")
        debris.mkdir(parents=True)
        (debris / "model.safetensors").write_bytes(b"partial")
        pulled = convert.pull("qwen3:0.6b")
        assert not pulled.already_present
        assert json.loads((pulled.path / store.MODEL_META_FILENAME).read_text())


class TestFindPulled:
    def test_find_after_pull(self, fake_mlx_convert):
        convert.pull("qwen3:0.6b")
        found = convert.find_pulled("qwen3:0.6b")
        assert found.already_present
        assert found.meta["hf_repo"] == "Qwen/Qwen3-0.6B"

    def test_find_unpulled_suggests_pull(self):
        with pytest.raises(convert.ModelResolutionError, match="silicon-forge pull"):
            convert.find_pulled("qwen3:0.6b")
