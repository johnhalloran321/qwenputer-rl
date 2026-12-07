import os
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: real-checkpoint integration test (skipped unless QWENPUTER_MODELS_DIR [+ QWENPUTER_ADAPTERS_DIR] is set)")
    config.addinivalue_line("markers", "model: needs real model weights (QWENPUTER_MODELS_DIR; chip8 tests also QWENPUTER_UPSTREAM_DIR); slow")


def _have(path):
    return Path(path).exists()


def pytest_collection_modifyitems(config, items):
    models = Path(os.environ.get("QWENPUTER_MODELS_DIR", "models"))
    up = Path(os.environ.get("QWENPUTER_UPSTREAM_DIR", "third_party/qwenputer"))
    for it in items:
        if "model" not in it.keywords:
            continue
        need = [models / "Qwen3.5-0.8B" / "config.json"]
        if "chip8" in it.name:
            need += [models / "Qwen3.5-0.8B-chip8" / "chipformer.json", up / "chipformer" / "__init__.py"]
        missing = [str(n) for n in need if not _have(n)]
        if missing:
            it.add_marker(pytest.mark.skip(reason="missing model files: " + ", ".join(missing)))
