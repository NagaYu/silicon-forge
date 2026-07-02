"""Unit tests for MLX bundle packaging, on a fake pulled model."""

import json
import tarfile

import pytest

from silicon_forge import convert, store
from silicon_forge.package import mlx_bundle


@pytest.fixture
def pulled_model(monkeypatch):
    def fake(hf_repo, mlx_path, bits, group_size):
        mlx_path.mkdir(parents=True)
        (mlx_path / "model.safetensors").write_bytes(b"\0" * 64)
        (mlx_path / "config.json").write_text("{}")
        (mlx_path / "tokenizer.json").write_text("{}")

    monkeypatch.setattr(convert, "_run_mlx_convert", fake)
    return convert.pull("qwen3:0.6b")


class TestPackageMLX:
    def test_bundle_contents(self, pulled_model):
        result = mlx_bundle.package_mlx("qwen3:0.6b")
        assert result.archive is None
        names = {p.name for p in result.path.iterdir()}
        assert names == {
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "bundle.json",
            "README.md",
        }
        # forge.json (store bookkeeping) must NOT leak into the bundle
        assert store.MODEL_META_FILENAME not in names

    def test_manifest_is_plain_json_with_provenance(self, pulled_model):
        result = mlx_bundle.package_mlx("qwen3:0.6b")
        manifest = json.loads((result.path / "bundle.json").read_text())
        assert manifest["kind"] == "mlx-bundle"
        assert manifest["model"]["hf_repo"] == "Qwen/Qwen3-0.6B"
        assert manifest["model"]["quantization"]["bits"] == 4
        assert set(manifest["files"]) == {"model.safetensors", "config.json", "tokenizer.json"}

    def test_readme_mentions_license_and_no_dependency(self, pulled_model):
        result = mlx_bundle.package_mlx("qwen3:0.6b")
        readme = (result.path / "README.md").read_text()
        assert "license" in readme.lower()
        assert "does not depend on silicon-forge" in readme

    def test_archive_flag_produces_tarball(self, pulled_model, tmp_path):
        result = mlx_bundle.package_mlx("qwen3:0.6b", output=tmp_path / "out", archive=True)
        assert result.archive is not None and result.archive.is_file()
        with tarfile.open(result.archive) as tar:
            assert any(m.name.endswith("bundle.json") for m in tar.getmembers())

    def test_refuses_nonempty_output(self, pulled_model, tmp_path):
        out = tmp_path / "occupied"
        out.mkdir()
        (out / "junk").write_text("x")
        with pytest.raises(mlx_bundle.PackagingError, match="not empty"):
            mlx_bundle.package_mlx("qwen3:0.6b", output=out)

    def test_unpulled_model_rejected(self):
        with pytest.raises(convert.ModelResolutionError, match="pull"):
            mlx_bundle.package_mlx("smollm2:135m")
