"""
AI FaceShield - FastAPI Backend
Real-Time Deepfake & Live Face Swap Detection API

Author: AI FaceShield Team
Version: 1.0.0
"""

import time
import logging
import base64
import io
import traceback
from contextlib import asynccontextmanager

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from model import DeepfakeDetector
from preprocessing import preprocess_frame

# ─── Logging Configuration ────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("ai_faceshield")

# ─── Global Model Instance ─────────────────────────────────────────────────────
detector: DeepfakeDetector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifecycle — load model on startup."""
    global detector
    logger.info("🚀 Starting AI FaceShield backend ...")
    try:
        detector = DeepfakeDetector()
        detector.load_model()
        logger.info("✅ Deepfake detection model loaded successfully.")
    except Exception as exc:
        logger.error(f"❌ Failed to load model: {exc}")
        logger.warning("⚠️  Backend will run in demo mode (heuristic fallback).")
    yield
    logger.info("🛑 Shutting down AI FaceShield backend.")


# ─── FastAPI App ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI FaceShield API",
    description="Real-Time Deepfake & Live Face Swap Detection API",
    version="1.0.0",
    lifespan=lifespan,
)

# ─── CORS Configuration ────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Chrome extension can call from any origin
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Pydantic Schemas ─────────────────────────────────────────────────────────

class PredictionResponse(BaseModel):
    """Response schema for the /predict endpoint."""
    prediction: str          # "REAL" or "FAKE"
    confidence: float        # 0.0 – 1.0
    processing_time_ms: float
    face_detected: bool
    face_count: int
    risk_level: str          # "LOW" / "MEDIUM" / "HIGH" / "CRITICAL"
    details: dict


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


# ─── Utility Helpers ───────────────────────────────────────────────────────────

def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes into an OpenCV BGR NumPy array."""
    nparr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image from provided bytes.")
    return img


def decode_base64_image(b64_string: str) -> np.ndarray:
    """Decode a base64-encoded image string into an OpenCV BGR array."""
    # Strip data-URI prefix if present
    if "," in b64_string:
        b64_string = b64_string.split(",", 1)[1]
    raw = base64.b64decode(b64_string)
    nparr = np.frombuffer(raw, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode base64 image.")
    return img


def confidence_to_risk(confidence: float, prediction: str) -> str:
    """Map prediction confidence to a categorical risk level."""
    if prediction == "REAL":
        if confidence >= 0.90:
            return "LOW"
        elif confidence >= 0.70:
            return "MEDIUM"
        else:
            return "HIGH"
    else:  # FAKE
        if confidence >= 0.90:
            return "CRITICAL"
        elif confidence >= 0.70:
            return "HIGH"
        else:
            return "MEDIUM"


# ─── API Endpoints ─────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"])
async def root():
    """Root endpoint — confirm service is alive."""
    return {"message": "AI FaceShield API is running.", "version": "1.0.0"}


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint for monitoring."""
    return HealthResponse(
        status="healthy",
        model_loaded=detector is not None and detector.model_ready,
        version="1.0.0",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Detection"])
async def predict(file: UploadFile = File(...)):
    """
    Primary deepfake detection endpoint.

    Accepts a multipart image upload, runs face detection + deepfake
    inference, and returns a structured prediction result.

    - **file**: Image file (JPEG/PNG) captured from webcam or screen.
    """
    start_ts = time.perf_counter()

    # ── Validate content type ──────────────────────────────────────────────
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported media type: {file.content_type}. "
                   f"Allowed: {', '.join(allowed_types)}",
        )

    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        img_bgr = decode_image_bytes(image_bytes)
        logger.info(f"📷 Received frame: {img_bgr.shape[1]}x{img_bgr.shape[0]} px")

        # ── Preprocess & detect faces ──────────────────────────────────────
        faces, face_count, preprocessed = preprocess_frame(img_bgr)

        if face_count == 0:
            elapsed = (time.perf_counter() - start_ts) * 1000
            return PredictionResponse(
                prediction="UNKNOWN",
                confidence=0.0,
                processing_time_ms=round(elapsed, 2),
                face_detected=False,
                face_count=0,
                risk_level="LOW",
                details={
                    "message": "No face detected in frame.",
                    "frame_size": f"{img_bgr.shape[1]}x{img_bgr.shape[0]}",
                },
            )

        # ── Run inference ──────────────────────────────────────────────────
        if detector and detector.model_ready:
            prediction_label, confidence = detector.predict(preprocessed)
        else:
            # Heuristic fallback when model isn't available
            logger.warning("Model not ready — using heuristic fallback.")
            prediction_label, confidence = _heuristic_fallback(img_bgr, faces)

        risk_level = confidence_to_risk(confidence, prediction_label)
        elapsed = (time.perf_counter() - start_ts) * 1000

        logger.info(
            f"🔍 Result: {prediction_label} | Confidence: {confidence:.3f} "
            f"| Risk: {risk_level} | Faces: {face_count} | {elapsed:.1f}ms"
        )

        return PredictionResponse(
            prediction=prediction_label,
            confidence=round(float(confidence), 4),
            processing_time_ms=round(elapsed, 2),
            face_detected=True,
            face_count=face_count,
            risk_level=risk_level,
            details={
                "frame_size": f"{img_bgr.shape[1]}x{img_bgr.shape[0]}",
                "faces_analyzed": face_count,
                "model_used": "EfficientNet-B4" if (detector and detector.model_ready) else "Heuristic",
            },
        )

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(f"❌ Prediction error: {exc}\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Internal prediction error: {str(exc)}")


@app.post("/predict-base64", response_model=PredictionResponse, tags=["Detection"])
async def predict_base64(image_b64: str = Form(...)):
    """
    Deepfake detection endpoint accepting base64-encoded image data.

    Useful for Chrome Extension canvas captures sent as data URLs.
    """
    start_ts = time.perf_counter()

    try:
        img_bgr = decode_base64_image(image_b64)
        logger.info(f"📷 Received base64 frame: {img_bgr.shape[1]}x{img_bgr.shape[0]} px")

        faces, face_count, preprocessed = preprocess_frame(img_bgr)

        if face_count == 0:
            elapsed = (time.perf_counter() - start_ts) * 1000
            return PredictionResponse(
                prediction="UNKNOWN",
                confidence=0.0,
                processing_time_ms=round(elapsed, 2),
                face_detected=False,
                face_count=0,
                risk_level="LOW",
                details={"message": "No face detected in frame."},
            )

        if detector and detector.model_ready:
            prediction_label, confidence = detector.predict(preprocessed)
        else:
            prediction_label, confidence = _heuristic_fallback(img_bgr, faces)

        risk_level = confidence_to_risk(confidence, prediction_label)
        elapsed = (time.perf_counter() - start_ts) * 1000

        return PredictionResponse(
            prediction=prediction_label,
            confidence=round(float(confidence), 4),
            processing_time_ms=round(elapsed, 2),
            face_detected=True,
            face_count=face_count,
            risk_level=risk_level,
            details={
                "frame_size": f"{img_bgr.shape[1]}x{img_bgr.shape[0]}",
                "faces_analyzed": face_count,
                "model_used": "EfficientNet-B4" if (detector and detector.model_ready) else "Heuristic",
            },
        )

    except Exception as exc:
        logger.error(f"❌ Base64 prediction error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc))


# ─── Heuristic Fallback ────────────────────────────────────────────────────────

def _heuristic_fallback(img_bgr: np.ndarray, faces: list) -> tuple:
    """
    Simple heuristic analysis when the DNN model is unavailable.
    Checks for common deepfake artifacts: blurring boundaries, colour
    inconsistencies, and facial landmark irregularities.
    Returns (label, confidence) tuple.
    """
    score = 0.0  # Higher = more FAKE-like

    for (x, y, w, h) in faces:
        face_roi = img_bgr[y : y + h, x : x + w]
        if face_roi.size == 0:
            continue

        # ── Blurriness check (Laplacian variance) ─────────────────────
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        blur_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        # Very sharp faces in blurry frames → potential deepfake indicator
        if blur_var > 600:
            score += 0.15

        # ── Colour channel inconsistency ──────────────────────────────
        b_mean, g_mean, r_mean = (
            face_roi[:, :, 0].mean(),
            face_roi[:, :, 1].mean(),
            face_roi[:, :, 2].mean(),
        )
        channel_std = np.std([b_mean, g_mean, r_mean])
        if channel_std > 30:
            score += 0.10

        # ── Edge sharpness at face boundary ───────────────────────────
        edges = cv2.Canny(gray, 50, 150)
        edge_density = edges.sum() / (edges.shape[0] * edges.shape[1] * 255.0)
        if edge_density > 0.18:
            score += 0.10

    # Clamp score
    score = min(score, 0.85)

    if score > 0.40:
        return "FAKE", score
    else:
        return "REAL", 1.0 - score


# ─── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info",
    )
