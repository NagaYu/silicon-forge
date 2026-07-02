"""Core AI packaging target — best-effort, honestly labeled.

Status as of 2026-07-02 (verified against live sources, not memory):

Core AI shipped at WWDC 2026 (June 8) and is weeks old. What we verified:

- Core AI models are ``.aimodel`` assets, loaded in Swift via
  ``CoreAILanguageModel(resourcesAt:)`` / ``LanguageModelSession``
  (WWDC26 sessions 324 "Meet Core AI" and 326 "Integrate on-device AI
  models into your app using Core AI").
- The conversion toolchain is PyTorch-based: ``coreai-torch`` (0.4.x on
  PyPI) captures a graph via ``torch.export`` and produces an
  ``AIProgram`` → ``.aimodel``. **LLM export is per-architecture "export
  recipes" in Apple's coreai-models repository, starting from the
  original PyTorch/Hugging Face weights — not from MLX-quantized
  weights.** There is no documented generic MLX → .aimodel path today.
- iOS deployment additionally requires ahead-of-time compilation with
  ``xcrun coreai-build compile Model.aimodel --platform iOS`` (Xcode 27
  toolchain).
- The community benchmark project github.com/john-rocky/apple-silicon-llm-bench
  (MIT) documents the pipeline end-to-end on real hardware — and also
  documents instability: the same export recipe produced a 2.2× slower
  artifact after a macOS 27 beta update, and a newer export lowered
  quantized layers in a way that regressed prefill 3.8×.

Given that, silicon-forge does NOT auto-generate .aimodel bundles yet:
the only documented LLM path starts from weights this tool doesn't keep
(original PyTorch), uses per-model recipes with no stable generic entry
point, and the toolchain's output characteristics are still shifting
between betas. Shipping guessed export code as if it worked would violate
this project's honesty rules. Instead, ``silicon-forge package --target
core-ai`` runs a real environment preflight and prints exactly where the
manual path is, so this module becomes trivially implementable the moment
Apple ships a stable generic export entry point.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
from dataclasses import dataclass

VERIFIED_ON = "2026-07-02"

REFERENCES = (
    ("Meet Core AI (WWDC26 session 324)", "https://developer.apple.com/videos/play/wwdc2026/324/"),
    (
        "Integrate on-device AI models into your app using Core AI (WWDC26 session 326)",
        "https://developer.apple.com/videos/play/wwdc2026/326/",
    ),
    ("Core AI PyTorch Extensions", "https://apple.github.io/coreai-torch"),
    (
        "Community pipeline reference (export → AOT compile → run, MIT)",
        "https://github.com/john-rocky/apple-silicon-llm-bench",
    ),
)


class CoreAINotSupportedError(RuntimeError):
    """Raised with a full, honest explanation of why and what to do instead."""


@dataclass(frozen=True)
class Preflight:
    """What the Core AI toolchain actually looks like on this machine."""

    coreai_torch_installed: bool
    coreai_build_available: bool

    def describe(self) -> list[str]:
        lines = []
        lines.append(
            "  coreai-torch (Python export package): "
            + ("installed" if self.coreai_torch_installed else "not installed")
        )
        lines.append(
            "  xcrun coreai-build (AOT compiler, Xcode 27 toolchain): "
            + ("found" if self.coreai_build_available else "not found")
        )
        return lines


def preflight() -> Preflight:
    """Check, for real, what Core AI tooling exists on this machine."""
    has_coreai_torch = importlib.util.find_spec("coreai_torch") is not None
    has_build = False
    if shutil.which("xcrun"):
        try:
            result = subprocess.run(
                ["xcrun", "--find", "coreai-build"], capture_output=True, timeout=10
            )
            has_build = result.returncode == 0
        except (OSError, subprocess.SubprocessError):
            has_build = False
    return Preflight(
        coreai_torch_installed=has_coreai_torch,
        coreai_build_available=has_build,
    )


def not_yet_message(check: Preflight) -> str:
    refs = "\n".join(f"  - {title}\n    {url}" for title, url in REFERENCES)
    return (
        "Core AI packaging is not implemented yet — honestly, not silently.\n"
        "\n"
        f"Why (verified against Apple's current docs on {VERIFIED_ON}):\n"
        "  Core AI (WWDC 2026) loads '.aimodel' assets, and the only documented\n"
        "  path for LLMs is per-model-architecture export recipes in Apple's\n"
        "  coreai-models repository, starting from the ORIGINAL PyTorch weights —\n"
        "  there is no generic MLX-weights → .aimodel export today, and community\n"
        "  reports show recipe output still changing between OS betas. Rather than\n"
        "  ship guessed code presented as working, this target stays a clear 'not\n"
        "  yet' until Apple provides a stable generic entry point.\n"
        "\n"
        "Your machine right now:\n" + "\n".join(check.describe()) + "\n"
        "\n"
        "The manual path that IS documented today:\n"
        "  1. Find your model's export recipe in Apple's coreai-models repository\n"
        "     (per-architecture; Qwen and others are covered).\n"
        "  2. Export from the original Hugging Face/PyTorch weights via coreai-torch.\n"
        "  3. For iOS targets, AOT-compile:\n"
        "     xcrun coreai-build compile Model.aimodel --platform iOS\n"
        "  4. Load in Swift with CoreAILanguageModel(resourcesAt:) — same session\n"
        "     API as the Foundation Models framework.\n"
        "\n"
        "References:\n" + refs + "\n"
        "\n"
        "Meanwhile, 'silicon-forge package --target mlx' produces a portable bundle\n"
        "that Foundation Models can already consume on-device via MLXLanguageModel.\n"
        "Track progress / say you want this: please open or upvote an issue."
    )


def package_core_ai(name: str, output=None) -> None:
    """Always raises CoreAINotSupportedError with the full explanation.

    (Signature kept identical in spirit to package_mlx so the CLI and future
    implementation slot in without churn.)
    """
    raise CoreAINotSupportedError(not_yet_message(preflight()))
