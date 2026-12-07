"""Download Qwen/Qwen3.5-0.8B from the Hugging Face Hub.

    python scripts/download.py [--out models/Qwen3.5-0.8B]
"""
import argparse
import os

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default="Qwen/Qwen3.5-0.8B")
ap.add_argument("--out", default=os.path.join(os.environ.get("QWENPUTER_MODELS_DIR", "models"), "Qwen3.5-0.8B"))
a = ap.parse_args()
print("DONE", snapshot_download(a.repo, local_dir=a.out))
