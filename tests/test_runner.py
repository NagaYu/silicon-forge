"""Unit tests for the GPU-free parts of the bench runner: device detection
and warm-run aggregation. Actual inference is covered by the integration test."""

import pytest

from silicon_forge.bench import runner


class TestDeviceInfo:
    def test_shape_and_types(self):
        info = runner.device_info()
        assert set(info) == {"chip", "memory_bytes", "os", "machine"}
        assert info["memory_bytes"] is None or isinstance(info["memory_bytes"], int)
        assert set(info["os"]) == {"name", "version"}

    def test_sysctl_failure_degrades_to_none(self, monkeypatch):
        monkeypatch.setattr(runner, "_sysctl", lambda key: None)
        info = runner.device_info()
        assert info["chip"] is None
        assert info["memory_bytes"] is None


class TestSummarizeWarmRuns:
    def test_median_not_mean(self):
        runs = [
            {"generation_tps": 10.0, "prompt_tps": 100.0},
            {"generation_tps": 11.0, "prompt_tps": 110.0},
            {"generation_tps": 2.0, "prompt_tps": 20.0},  # one thermal hiccup
        ]
        summary = runner.summarize_warm_runs(runs)
        assert summary["generation_tps_median"] == 10.0  # mean would be ~7.7
        assert summary["prompt_tps_median"] == 100.0
        assert summary["runs"] == 3
        assert summary["per_run"] == runs  # raw values preserved

    def test_empty_runs_rejected(self):
        with pytest.raises(runner.BenchmarkError):
            runner.summarize_warm_runs([])
