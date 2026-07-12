"""
AI FaceShield - Image Utility Functions
========================================
Shared image manipulation helpers used across the backend.

Author: AI FaceShield Team
"""

import base64
import io
import logging
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger("ai_faceshield.utils.image")


# ─── Encoding / Decoding ───────────────────────────────────────────────────────

def numpy_to_base64(img_bgr: np.ndarray, fmt: str = "JPEG", quality: int = 85) -> str:
    """
    Encode an OpenCV BGR image to a base64 data-URI string.

    Args:
        img_bgr: OpenCV BGR image
        fmt: Output format ("JPEG" or "PNG")
        quality: JPEG quality (1-100)

    Returns:
        Base64 data-URI string, e.g. "data:image/jpeg;base64,..."
    """
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    buffer = io.BytesIO()
    pil_img.save(buffer, format=fmt, quality=quality)
    buffer.seek(0)

    b64 = base64.b64encode(buffer.read()).decode("utf-8")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def base64_to_numpy(b64_string: str) -> Optional[np.ndarray]:
    """
    Decode a base64 data-URI or raw base64 string to a BGR NumPy array.

    Args:
        b64_string: Base64 string (with or without data-URI prefix)

    Returns:
        OpenCV BGR image array, or None on failure
    """
    try:
        if "," in b64_string:
            b64_string = b64_string.split(",", 1)[1]

        raw = base64.b64decode(b64_string)
        nparr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return img
    except Exception as exc:
        logger.error(f"Failed to decode base64 image: {exc}")
        return None


def pil_to_numpy_bgr(pil_img: Image.Image) -> np.ndarray:
    """Convert PIL Image (RGB) to OpenCV BGR array."""
    rgb = np.array(pil_img)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def numpy_bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    """Convert OpenCV BGR array to PIL Image (RGB)."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


# ─── Resizing & Cropping ───────────────────────────────────────────────────────

def resize_keep_aspect(
    img: np.ndarray,
    max_width: int = 640,
    max_height: int = 640,
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """
    Resize an image to fit within max dimensions, preserving aspect ratio.

    Args:
        img: Input image (any channels)
        max_width: Maximum output width
        max_height: Maximum output height
        interpolation: OpenCV interpolation flag

    Returns:
        Resized image
    """
    h, w = img.shape[:2]
    scale = min(max_width / w, max_height / h, 1.0)

    if scale >= 1.0:
        return img  # No upscaling

    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(img, (new_w, new_h), interpolation=interpolation)


def center_crop(img: np.ndarray, crop_w: int, crop_h: int) -> np.ndarray:
    """
    Crop the centre of an image to the specified dimensions.

    Args:
        img: Input image
        crop_w: Crop width
        crop_h: Crop height

    Returns:
        Cropped image
    """
    h, w = img.shape[:2]
    start_x = max(0, (w - crop_w) // 2)
    start_y = max(0, (h - crop_h) // 2)
    end_x = min(w, start_x + crop_w)
    end_y = min(h, start_y + crop_h)
    return img[start_y:end_y, start_x:end_x]


# ─── Frame Enhancement ────────────────────────────────────────────────────────

def enhance_for_detection(img_bgr: np.ndarray) -> np.ndarray:
    """
    Apply mild enhancement to improve face detection in dark/low-contrast frames.

    Operations:
    1. CLAHE (Contrast Limited Adaptive Histogram Equalization) on L channel
    2. Mild Gaussian blur to reduce noise

    Args:
        img_bgr: Input BGR frame

    Returns:
        Enhanced BGR frame
    """
    # Convert to LAB colour space
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    # Apply CLAHE to L channel
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)

    # Merge and convert back
    enhanced_lab = cv2.merge([l_enhanced, a_channel, b_channel])
    enhanced_bgr = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

    # Denoise
    denoised = cv2.GaussianBlur(enhanced_bgr, (3, 3), 0)

    return denoised


# ─── Visualisation ────────────────────────────────────────────────────────────

def overlay_hud(
    img_bgr: np.ndarray,
    prediction: str,
    confidence: float,
    risk_level: str,
    face_count: int,
    processing_ms: float,
) -> np.ndarray:
    """
    Overlay a HUD (Heads-Up Display) on the frame with detection results.

    Args:
        img_bgr: Input frame
        prediction: "REAL" | "FAKE" | "UNKNOWN"
        confidence: Float 0.0–1.0
        risk_level: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
        face_count: Number of faces detected
        processing_ms: Inference latency in ms

    Returns:
        Annotated frame
    """
    frame = img_bgr.copy()
    h, w = frame.shape[:2]

    # ── Colour scheme ──────────────────────────────────────────────────────
    colour_map = {
        "REAL": (0, 210, 80),
        "FAKE": (0, 60, 220),
        "UNKNOWN": (200, 200, 0),
    }
    risk_colour = {
        "LOW": (0, 210, 80),
        "MEDIUM": (0, 180, 220),
        "HIGH": (0, 120, 255),
        "CRITICAL": (0, 40, 255),
    }

    label_col = colour_map.get(prediction, (200, 200, 200))
    risk_col = risk_colour.get(risk_level, (200, 200, 200))

    # ── Semi-transparent header bar ────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), (20, 20, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # ── Status text ────────────────────────────────────────────────────────
    cv2.putText(frame, "AI FaceShield", (10, 22),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 180, 255), 1, cv2.LINE_AA)

    status_text = f"{prediction} | {confidence:.1%} | Risk: {risk_level}"
    cv2.putText(frame, status_text, (10, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, label_col, 1, cv2.LINE_AA)

    # ── Bottom bar ─────────────────────────────────────────────────────────
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 30), (w, h), (20, 20, 30), -1)
    cv2.addWeighted(overlay2, 0.7, frame, 0.3, 0, frame)

    bottom_text = f"Faces: {face_count}   |   Latency: {processing_ms:.0f}ms"
    cv2.putText(frame, bottom_text, (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)

    return frame


# ─── File I/O ─────────────────────────────────────────────────────────────────

def save_frame(img_bgr: np.ndarray, path: str, quality: int = 90) -> bool:
    """
    Save an OpenCV BGR frame to disk.

    Args:
        img_bgr: Image to save
        path: Destination file path (JPEG or PNG detected from extension)
        quality: JPEG quality (ignored for PNG)

    Returns:
        True on success
    """
    try:
        ext = Path(path).suffix.lower()
        if ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, quality]
        elif ext == ".png":
            params = [cv2.IMWRITE_PNG_COMPRESSION, 3]
        else:
            params = []

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(path, img_bgr, params)
        if not success:
            logger.error(f"cv2.imwrite failed for: {path}")
        return success
    except Exception as exc:
        logger.error(f"Error saving frame to {path}: {exc}")
        return False
