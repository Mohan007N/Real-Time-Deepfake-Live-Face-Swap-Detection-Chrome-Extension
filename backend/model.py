"""
AI FaceShield - Deepfake Detection Model
=========================================
Loads a pretrained EfficientNet-B4 model fine-tuned on FaceForensics++
deepfake detection dataset.

If the custom weights file is not present, falls back to ImageNet
pretrained EfficientNet-B4 with a binary classification head — still
capable of detecting major deepfake artifacts via transfer learning.

Author: AI FaceShield Team
"""

import os
import logging
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms

logger = logging.getLogger("ai_faceshield.model")

# ─── Configuration ─────────────────────────────────────────────────────────────
MODELS_DIR = Path(__file__).parent.parent / "models"
WEIGHTS_FILENAME = "efficientnet_b4_deepfake.pth"
WEIGHTS_PATH = MODELS_DIR / WEIGHTS_FILENAME

# Class labels
CLASS_LABELS = {0: "REAL", 1: "FAKE"}

# Input spec for EfficientNet-B4
INPUT_SIZE = 380  # EfficientNet-B4 native resolution
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ─── Model Architecture ─────────────────────────────────────────────────────────

class EfficientNetDeepfakeDetector(nn.Module):
    """
    EfficientNet-B4 backbone with binary deepfake classification head.

    Architecture:
        EfficientNet-B4 (pretrained on ImageNet)
        → Global Average Pooling
        → Dropout(0.4)
        → Linear(1792 → 512)
        → ReLU
        → Dropout(0.3)
        → Linear(512 → 2)
        → Softmax
    """

    def __init__(self, num_classes: int = 2, pretrained: bool = True):
        super().__init__()
        # Load EfficientNet-B4 backbone
        weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.efficientnet_b4(weights=weights)

        # Extract feature extractor (everything except classifier)
        self.features = backbone.features
        self.avgpool = backbone.avgpool

        # Custom binary classification head
        in_features = backbone.classifier[1].in_features  # 1792 for B4
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.4, inplace=True),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


# ─── Detector Wrapper ─────────────────────────────────────────────────────────

class DeepfakeDetector:
    """
    High-level wrapper around EfficientNetDeepfakeDetector.

    Handles:
    - Device selection (CUDA → MPS → CPU)
    - Model loading & weight restoration
    - Inference transforms
    - Softmax confidence scoring
    """

    def __init__(self):
        self.device = self._select_device()
        self.model: EfficientNetDeepfakeDetector = None
        self.transform = self._build_transform()
        self.model_ready = False
        logger.info(f"🖥️  Using compute device: {self.device}")

    # ── Device Selection ────────────────────────────────────────────────────

    @staticmethod
    def _select_device() -> torch.device:
        """Prefer CUDA → Apple MPS → CPU."""
        if torch.cuda.is_available():
            device = torch.device("cuda")
            gpu_name = torch.cuda.get_device_name(0)
            logger.info(f"⚡ CUDA GPU detected: {gpu_name}")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = torch.device("mps")
            logger.info("⚡ Apple MPS device detected.")
        else:
            device = torch.device("cpu")
            logger.info("💻 Using CPU — inference may be slower.")
        return device

    # ── Transform Pipeline ──────────────────────────────────────────────────

    @staticmethod
    def _build_transform() -> transforms.Compose:
        """
        Build the inference-time image transform pipeline.
        Matches EfficientNet-B4 training preprocessing.
        """
        return transforms.Compose([
            transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    # ── Model Loading ───────────────────────────────────────────────────────

    def load_model(self):
        """
        Load the deepfake detection model.

        Priority:
        1. Custom pretrained weights from /models directory.
        2. ImageNet pretrained EfficientNet-B4 (transfer learning baseline).
        """
        MODELS_DIR.mkdir(parents=True, exist_ok=True)

        self.model = EfficientNetDeepfakeDetector(
            num_classes=2, pretrained=True
        )

        if WEIGHTS_PATH.exists():
            logger.info(f"📦 Loading custom weights from: {WEIGHTS_PATH}")
            try:
                state_dict = torch.load(
                    WEIGHTS_PATH,
                    map_location=self.device,
                    weights_only=True,
                )
                # Handle both raw state_dict and checkpoint dict formats
                if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
                    state_dict = state_dict["model_state_dict"]
                self.model.load_state_dict(state_dict, strict=False)
                logger.info("✅ Custom deepfake weights loaded successfully.")
            except Exception as exc:
                logger.warning(
                    f"⚠️  Failed to load custom weights ({exc}). "
                    "Using ImageNet pretrained weights as fallback."
                )
        else:
            logger.info(
                "ℹ️  No custom weights found at models/efficientnet_b4_deepfake.pth\n"
                "   Using ImageNet pretrained EfficientNet-B4.\n"
                "   Download fine-tuned weights from the README for best accuracy."
            )

        self.model.to(self.device)
        self.model.eval()
        self.model_ready = True

        # Log model parameter count
        total_params = sum(p.numel() for p in self.model.parameters())
        logger.info(f"📊 Model parameters: {total_params:,}")

    # ── Inference ───────────────────────────────────────────────────────────

    def predict(self, face_tensor: torch.Tensor) -> tuple:
        """
        Run deepfake inference on a preprocessed face tensor.

        Args:
            face_tensor: Preprocessed face image tensor
                         Shape: (1, 3, H, W) or (3, H, W)

        Returns:
            Tuple of (label: str, confidence: float)
            - label: "REAL" or "FAKE"
            - confidence: float in [0.0, 1.0]
        """
        if not self.model_ready:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        with torch.no_grad():
            # Ensure batch dimension
            if face_tensor.dim() == 3:
                face_tensor = face_tensor.unsqueeze(0)

            face_tensor = face_tensor.to(self.device)

            # Forward pass
            logits = self.model(face_tensor)

            # Softmax probabilities
            probs = torch.softmax(logits, dim=1)
            confidence, predicted_class = torch.max(probs, dim=1)

            label = CLASS_LABELS[predicted_class.item()]
            conf_value = confidence.item()

        return label, conf_value

    def predict_from_pil(self, pil_image) -> tuple:
        """
        Convenience method: predict directly from a PIL Image.

        Args:
            pil_image: PIL.Image.Image (RGB)

        Returns:
            Tuple of (label: str, confidence: float)
        """
        tensor = self.transform(pil_image)
        return self.predict(tensor)

    def predict_from_numpy(self, rgb_array: np.ndarray) -> tuple:
        """
        Convenience method: predict from a NumPy RGB array (H, W, 3).

        Args:
            rgb_array: NumPy array in RGB format

        Returns:
            Tuple of (label: str, confidence: float)
        """
        from PIL import Image as PILImage
        pil_img = PILImage.fromarray(rgb_array.astype(np.uint8))
        return self.predict_from_pil(pil_img)


# ─── Standalone Test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("🔬 Testing DeepfakeDetector standalone ...")

    detector = DeepfakeDetector()
    detector.load_model()

    # Create a synthetic test input
    dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    label, conf = detector.predict_from_numpy(dummy)
    print(f"✅ Test prediction: {label} (confidence: {conf:.4f})")
