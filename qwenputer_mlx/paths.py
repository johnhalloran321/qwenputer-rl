"""Where models and the upstream Qwenputer checkout live (all overridable, nothing hardcoded).

Environment variables
  QWENPUTER_MODELS_DIR    directory holding `Qwen3.5-0.8B/` and `Qwen3.5-0.8B-chip8/`  (default: ./models)
  QWENPUTER_UPSTREAM_DIR  checkout of https://github.com/divagr18/qwenputer             (default: ./third_party/qwenputer)
"""
import os
import sys
from pathlib import Path

BASE_NAME = "Qwen3.5-0.8B"
CHIP_NAME = "Qwen3.5-0.8B-chip8"
UPSTREAM_URL = "https://github.com/divagr18/qwenputer"


def models_dir() -> Path:
    return Path(os.environ.get("QWENPUTER_MODELS_DIR", "models")).expanduser()


def upstream_dir() -> Path:
    return Path(os.environ.get("QWENPUTER_UPSTREAM_DIR", "third_party/qwenputer")).expanduser()


def add_path_args(ap) -> None:
    """Add --model-dir / --upstream-dir to an argparse parser (see apply_path_args)."""
    ap.add_argument("--model-dir", default=None,
                    help=f"directory holding {BASE_NAME}/ and {CHIP_NAME}/ (env QWENPUTER_MODELS_DIR, default ./models)")
    ap.add_argument("--upstream-dir", default=None,
                    help="checkout of the upstream qwenputer repo, needed for --arm chip8 "
                         "(env QWENPUTER_UPSTREAM_DIR, default ./third_party/qwenputer)")


def apply_path_args(args) -> None:
    """Export CLI overrides through the environment so every module sees them (call before get_arm)."""
    if getattr(args, "model_dir", None):
        os.environ["QWENPUTER_MODELS_DIR"] = args.model_dir
    if getattr(args, "upstream_dir", None):
        os.environ["QWENPUTER_UPSTREAM_DIR"] = args.upstream_dir


def ensure_upstream() -> Path:
    """Put the upstream `chipformer` package on sys.path or raise a clear error."""
    up = upstream_dir()
    if not (up / "chipformer" / "__init__.py").exists():
        raise RuntimeError(
            f"Upstream Qwenputer checkout not found at '{up}' (expected '{up}/chipformer/'). "
            f"Clone {UPSTREAM_URL} and point --upstream-dir / QWENPUTER_UPSTREAM_DIR at it. "
            "It is needed for the BIOS token ids and the prompt/tool definitions of the chip8 arm.")
    if str(up.resolve()) not in sys.path:
        sys.path.insert(0, str(up.resolve()))
    return up
