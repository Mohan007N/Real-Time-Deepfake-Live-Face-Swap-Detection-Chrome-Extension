"""
AI FaceShield - Model Download & Management Utility
====================================================
Downloads pretrained deepfake detection weights and verifies integrity.

Author: AI FaceShield Team
"""

import os
import sys
import hashlib
import logging
import urllib.request
from pathlib import Path
from typing import Optional

logger = logging.getLogger("ai_faceshield.utils.download")

# ─── Configuration ─────────────────────────────────────────────────────────────
MODELS_DIR = Path(__file__).parent.parent / "models"

# Model registry — add more pretrained weights URLs here
MODEL_REGISTRY = {
    "efficientnet_b4_deepfake": {
        "description": "EfficientNet-B4 fine-tuned on FaceForensics++ (FF++)",
        "filename": "efficientnet_b4_deepfake.pth",
        # NOTE: Replace this URL with actual hosted weights.
        # Options:
        # 1. Host on HuggingFace Hub: https://huggingface.co/your-org/faceshield/resolve/main/efficientnet_b4_deepfake.pth
        # 2. Google Drive direct link (use gdown)
        # 3. AWS S3 / Azure Blob
        "url": "https://huggingface.co/your-org/ai-faceshield/resolve/main/efficientnet_b4_deepfake.pth",
        "sha256": None,   # Set to expected SHA256 hex string for verification
        "size_mb": 74,    # Approximate size
    },
}


def download_weights(
    model_key: str = "efficientnet_b4_deepfake",
    force: bool = False,
    progress: bool = True,
) -> Optional[Path]:
    """
    Download pretrained model weights if not already present.

    Args:
        model_key: Key into MODEL_REGISTRY
        force: Re-download even if file exists
        progress: Show download progress bar

    Returns:
        Path to downloaded weights file, or None on failure
    """
    if model_key not in MODEL_REGISTRY:
        logger.error(f"Unknown model key: {model_key}. Available: {list(MODEL_REGISTRY.keys())}")
        return None

    info = MODEL_REGISTRY[model_key]
    dest_path = MODELS_DIR / info["filename"]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and not force:
        logger.info(f"✅ Weights already exist: {dest_path}")
        if info["sha256"] and not verify_checksum(dest_path, info["sha256"]):
            logger.warning("⚠️  Checksum mismatch — re-downloading.")
        else:
            return dest_path

    logger.info(f"⬇️  Downloading {info['description']} (~{info['size_mb']} MB) ...")
    logger.info(f"   URL: {info['url']}")
    logger.info(f"   Destination: {dest_path}")

    try:
        if progress:
            _download_with_progress(info["url"], dest_path)
        else:
            urllib.request.urlretrieve(info["url"], dest_path)

        if info["sha256"]:
            if verify_checksum(dest_path, info["sha256"]):
                logger.info("✅ Checksum verified.")
            else:
                logger.error("❌ Checksum verification failed — file may be corrupt.")
                dest_path.unlink(missing_ok=True)
                return None

        logger.info(f"✅ Download complete: {dest_path}")
        return dest_path

    except Exception as exc:
        logger.error(f"❌ Download failed: {exc}")
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        return None


def _download_with_progress(url: str, dest_path: Path):
    """Download file with a simple progress indicator."""
    def reporthook(block_num, block_size, total_size):
        if total_size > 0:
            downloaded = block_num * block_size
            pct = min(downloaded / total_size * 100, 100)
            bar_len = 40
            filled = int(bar_len * pct / 100)
            bar = "█" * filled + "░" * (bar_len - filled)
            mb_done = downloaded / 1_048_576
            mb_total = total_size / 1_048_576
            print(f"\r  [{bar}] {pct:.1f}% ({mb_done:.1f}/{mb_total:.1f} MB)", end="", flush=True)
        else:
            mb_done = (block_num * block_size) / 1_048_576
            print(f"\r  Downloaded {mb_done:.1f} MB ...", end="", flush=True)

    urllib.request.urlretrieve(url, dest_path, reporthook=reporthook)
    print()  # New line after progress


def verify_checksum(file_path: Path, expected_sha256: str) -> bool:
    """
    Verify file SHA256 checksum.

    Args:
        file_path: Path to the file
        expected_sha256: Expected hex string

    Returns:
        True if checksums match
    """
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)

    actual = sha256.hexdigest()
    return actual.lower() == expected_sha256.lower()


def list_available_models():
    """Print all available models in the registry."""
    print("\n📦 Available Pretrained Models:")
    print("-" * 60)
    for key, info in MODEL_REGISTRY.items():
        downloaded = "✅" if (MODELS_DIR / info["filename"]).exists() else "⬇️"
        print(f"  {downloaded} [{key}] {info['description']}")
        print(f"     File: {info['filename']} (~{info['size_mb']} MB)")
    print()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    list_available_models()

    if "--download" in sys.argv:
        key = "efficientnet_b4_deepfake"
        result = download_weights(key, force="--force" in sys.argv)
        if result:
            print(f"\n✅ Ready: {result}")
        else:
            print("\n❌ Download failed. Check the URL in utils/download_weights.py")
            sys.exit(1)
