"""Tests for the Core AI target's honest not-yet-implemented path."""

import pytest

from silicon_forge.package import core_ai_bundle


class TestPreflight:
    def test_preflight_reports_reality(self):
        check = core_ai_bundle.preflight()
        # Values are machine-dependent; the contract is that they are booleans
        # determined by real probes, and describe() renders both lines.
        assert isinstance(check.coreai_torch_installed, bool)
        assert isinstance(check.coreai_build_available, bool)
        assert len(check.describe()) == 2


class TestHonestFailure:
    def test_package_core_ai_raises_with_full_explanation(self):
        with pytest.raises(core_ai_bundle.CoreAINotSupportedError) as exc_info:
            core_ai_bundle.package_core_ai("qwen3:0.6b")
        message = str(exc_info.value)
        # The message must be honest and actionable, not a bare stub.
        assert "not implemented yet" in message
        assert core_ai_bundle.VERIFIED_ON in message
        assert "coreai-build" in message  # the real AOT compile step
        assert "developer.apple.com" in message  # primary sources cited
        assert "--target mlx" in message  # working alternative offered

    def test_message_never_pretends_to_work(self):
        msg = core_ai_bundle.not_yet_message(core_ai_bundle.preflight())
        assert ".aimodel" in msg
        assert "guessed code" in msg
