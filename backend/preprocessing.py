"""
AI FaceShield - Frame Preprocessing Pipeline
==============================================
Handles face detection and image preprocessing for deepfake inference.

Detection pipeline:
1. MediaPipe Face Detection (primary — fast & accurate)
2. OpenCV Haar Cascade (fallback — robust)

Preprocessing pipeline:
- Crop largest detected face region (with padding)
- Resize to model input size
- Convert BGR → RGB → Tensor
- Apply ImageNet normalization

Author: AI FaceShield Team
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torchvision.transforms as transforms

logger = logging.getLogger("ai_faceshield.preprocessing")

# ─── Constants ─────────────────────────────────────────────────────────────────
INPUT_SIZE = 380        # EfficientNet-B4 native input
FACE_PAD_RATIO = 0.15   # 15% padding around face crop
MIN_FACE_SIZE = 40      # Minimum face dimension in pixels

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Haar cascade path (bundled with OpenCV)
HAAR_CASCADE_PATH = str(
    Path(cv2.__file__).parent / "data" / "haarcascade_frontalface_default.xml"
)

# ─── Transform Pipeline ────────────────────────────────────────────────────────
_inference_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((INPUT_SIZE, INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ─── MediaPipe Detector ────────────────────────────────────────────────────────

class MediaPipeFaceDetector:
    """
    MediaPipe-based face detector.
    Lazy-initialised to avoid import cost if MediaPipe is not installed.
    """

    def __init__(self):
        self._detector = None
        self._available = False
        self._init()

    def _init(self):
        """Attempt to initialise MediaPipe FaceDetection."""
        try:
            import mediapipe as mp
            self._mp_face = mp.solutions.face_detection
            self._detector = self._mp_face.FaceDetection(
                model_selection=1,          # 1 = full-range model (up to 5m)
                min_detection_confidence=0.5,
            )
            self._available = True
            logger.info("✅ MediaPipe face detector initialised.")
        except ImportError:
            logger.warning("⚠️  MediaPipe not installed — falling back to Haar cascade.")
        except Exception as exc:
            logger.warning(f"⚠️  MediaPipe init failed ({exc}) — using Haar cascade.")

    @property
    def available(self) -> bool:
        return self._available

    def detect(self, img_bgr: np.ndarray) -> list:
        """
        Detect faces using MediaPipe.

        Args:
            img_bgr: OpenCV BGR image array

        Returns:
            List of (x, y, w, h) bounding boxes
        """
        if not self._available or self._detector is None:
            return []

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        results = self._detector.process(img_rgb)

        faces = []
        if results.detections:
            h, w = img_bgr.shape[:2]
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                bw = int(bbox.width * w)
                bh = int(bbox.height * h)

                # Clamp to image bounds
                x = max(0, x)
                y = max(0, y)
                bw = min(bw, w - x)
                bh = min(bh, h - y)

                if bw >= MIN_FACE_SIZE and bh >= MIN_FACE_SIZE:
                    faces.append((x, y, bw, bh))

        return faces


# ─── Haar Cascade Detector ────────────────────────────────────────────────────

class HaarCascadeFaceDetector:
    """OpenCV Haar Cascade face detector (fallback)."""

    def __init__(self):
        self._cascade: Optional[cv2.CascadeClassifier] = None
        self._init()

    def _init(self):
        if Path(HAAR_CASCADE_PATH).exists():
            self._cascade = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
            if self._cascade.empty():
                logger.warning("⚠️  Haar cascade XML loaded but empty.")
                self._cascade = None
            else:
                logger.info("✅ Haar cascade face detector initialised.")
        else:
            logger.error(f"❌ Haar cascade file not found: {HAAR_CASCADE_PATH}")

    def detect(self, img_bgr: np.ndarray) -> list:
        """
        Detect faces using Haar cascade.

        Args:
            img_bgr: OpenCV BGR image array

        Returns:
            List of (x, y, w, h) bounding boxes
        """
        if self._cascade is None:
            return []

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)  # Improve detection in varying lighting

        detections = self._cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(MIN_FACE_SIZE, MIN_FACE_SIZE),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )

        if len(detections) == 0:
            return []

        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in detections]


# ─── Singleton Detectors ───────────────────────────────────────────────────────
_mp_detector = MediaPipeFaceDetector()
_haar_detector = HaarCascadeFaceDetector()


# ─── Face Detection ─────────────────────────────────────────────────────────────

def detect_faces(img_bgr: np.ndarray) -> list:
    """
    Detect all faces in an image using MediaPipe (primary) or
    Haar cascade (fallback).

    Args:
        img_bgr: OpenCV BGR image

    Returns:
        List of (x, y, w, h) tuples for each detected face.
        Empty list if no faces found.
    """
    # Primary: MediaPipe
    if _mp_detector.available:
        faces = _mp_detector.detect(img_bgr)
        if faces:
            return faces
        # MediaPipe found nothing; try Haar
        logger.debug("MediaPipe found no faces — trying Haar cascade.")

    # Fallback: Haar Cascade
    return _haar_detector.detect(img_bgr)


# ─── Face Crop ─────────────────────────────────────────────────────────────────

def crop_face(img_bgr: np.ndarray, bbox: tuple, pad_ratio: float = FACE_PAD_RATIO) -> np.ndarray:
    """
    Crop and pad a face region from an image.

    Args:
        img_bgr: Full frame (BGR)
        bbox: (x, y, w, h) bounding box
        pad_ratio: Fraction of face size to pad on each side

    Returns:
        Cropped BGR face image
    """
    h_img, w_img = img_bgr.shape[:2]
    x, y, w, h = bbox

    # Add padding
    pad_x = int(w * pad_ratio)
    pad_y = int(h * pad_ratio)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(w_img, x + w + pad_x)
    y2 = min(h_img, y + h + pad_y)

    face_crop = img_bgr[y1:y2, x1:x2]
    return face_crop


# ─── Main Preprocessing Entry Point ───────────────────────────────────────────

def preprocess_frame(img_bgr: np.ndarray) -> tuple:
    """
    Full preprocessing pipeline:
    detect faces → crop largest face → resize → normalise → tensorise.

    Args:
        img_bgr: Raw webcam/screen frame in BGR format

    Returns:
        Tuple of:
        - faces: list of (x, y, w, h) for all detected faces
        - face_count: int
        - tensor: torch.Tensor of shape (1, 3, H, W) ready for model,
                  or None if no face detected
    """
    # ── Step 1: Face Detection ──────────────────────────────────────────────
    faces = detect_faces(img_bgr)
    face_count = len(faces)

    if face_count == 0:
        return [], 0, None

    # ── Step 2: Select Largest Face ─────────────────────────────────────────
    # Sort by area descending, pick the largest face for analysis
    largest_face = max(faces, key=lambda b: b[2] * b[3])

    # ── Step 3: Crop Face Region ─────────────────────────────────────────────
    face_bgr = crop_face(img_bgr, largest_face)
    if face_bgr.size == 0:
        logger.warning("⚠️  Face crop resulted in empty array.")
        return faces, face_count, None

    # ── Step 4: Convert BGR → RGB ─────────────────────────────────────────────
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)

    # ── Step 5: Apply Transform (Resize + ToTensor + Normalise) ──────────────
    tensor = _inference_transform(face_rgb)   # Shape: (3, H, W)
    tensor = tensor.unsqueeze(0)              # Shape: (1, 3, H, W)

    logger.debug(
        f"Preprocessed face | bbox={largest_face} | "
        f"crop={face_bgr.shape[1]}x{face_bgr.shape[0]} | "
        f"tensor={tensor.shape}"
    )

    return faces, face_count, tensor


# ─── Utility Functions ─────────────────────────────────────────────────────────

def draw_face_boxes(img_bgr: np.ndarray, faces: list, label: str = "", confidence: float = 0.0) -> np.ndarray:
    """
    Draw bounding boxes and prediction labels on a frame.
    Useful for debugging and visualisation.

    Args:
        img_bgr: Input frame
        faces: List of (x, y, w, h) bounding boxes
        label: Prediction label ("REAL" / "FAKE")
        confidence: Prediction confidence

    Returns:
        Annotated BGR frame
    """
    annotated = img_bgr.copy()

    color_map = {"REAL": (0, 200, 0), "FAKE": (0, 0, 220), "": (200, 200, 0)}
    colour = color_map.get(label, (200, 200, 0))

    for (x, y, w, h) in faces:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), colour, 2)

        if label:
            text = f"{label}: {confidence:.1%}"
            text_y = max(y - 10, 20)
            cv2.putText(
                annotated, text,
                (x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, colour, 2, cv2.LINE_AA,
            )

    return annotated


def frame_quality_check(img_bgr: np.ndarray) -> dict:
    """
    Assess frame quality before running inference.

    Returns:
        dict with keys: is_acceptable (bool), blur_score (float),
        brightness (float), contrast (float)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Laplacian variance — higher = sharper
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Brightness and contrast
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # Heuristic thresholds
    is_acceptable = (
        blur_score >= 30      # Not too blurry
        and brightness >= 20  # Not too dark
        and brightness <= 235 # Not too bright (overexposed)
        and contrast >= 10    # Has visible detail
    )

    return {
        "is_acceptable": is_acceptable,
        "blur_score": round(blur_score, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
    }
