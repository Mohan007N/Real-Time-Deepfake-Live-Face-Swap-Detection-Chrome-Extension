"""
AI FaceShield — Backend Test Suite
====================================
Tests for the FastAPI backend endpoints and preprocessing pipeline.

Run with:
    pytest tests/ -v
    pytest tests/ -v --tb=short
"""

import io
import time
import base64
import pytest
import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

# ── Patch model loading before import ─────────────────────────────────────────
import sys
import os

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from main import app

client = TestClient(app)


# ── Helpers ────────────────────────────────────────────────────────────────────
def make_test_image(width: int = 320, height: int = 240, mode: str = "RGB") -> bytes:
    """Generate a random test image as JPEG bytes."""
    arr = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
    pil = Image.fromarray(arr, mode)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def make_face_image() -> bytes:
    """Generate a synthetic face-like image (skin-tone rectangle)."""
    arr = np.zeros((240, 320, 3), dtype=np.uint8)
    # Skin-tone face region
    arr[40:200, 80:240] = [180, 140, 110]
    # Eyes (dark circles)
    arr[80:100, 110:130] = [30, 20, 20]
    arr[80:100, 190:210] = [30, 20, 20]
    # Nose
    arr[130:150, 150:170] = [160, 120, 100]
    # Mouth
    arr[165:175, 120:200] = [140, 80, 80]

    pil = Image.fromarray(arr, "RGB")
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


# ── Root & Health Tests ────────────────────────────────────────────────────────
class TestHealth:
    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data

    def test_health_endpoint(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status"       in data
        assert "model_loaded" in data
        assert "version"      in data
        assert data["status"] == "healthy"


# ── Predict Endpoint Tests ─────────────────────────────────────────────────────
class TestPredictEndpoint:
    def test_predict_accepts_jpeg(self):
        """POST /predict with a JPEG image should return 200."""
        img_bytes = make_test_image()
        response = client.post(
            "/predict",
            files={"file": ("test_frame.jpg", img_bytes, "image/jpeg")},
        )
        assert response.status_code == 200

    def test_predict_response_schema(self):
        """Response must include all required fields."""
        img_bytes = make_test_image()
        response = client.post(
            "/predict",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        data = response.json()

        required_fields = [
            "prediction", "confidence", "processing_time_ms",
            "face_detected", "face_count", "risk_level", "details"
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

    def test_predict_confidence_range(self):
        """Confidence must be in [0.0, 1.0]."""
        img_bytes = make_test_image()
        response = client.post(
            "/predict",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        data = response.json()
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_valid_prediction_label(self):
        """Prediction label must be REAL, FAKE, or UNKNOWN."""
        img_bytes = make_test_image()
        response = client.post(
            "/predict",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        data = response.json()
        assert data["prediction"] in {"REAL", "FAKE", "UNKNOWN"}

    def test_predict_valid_risk_level(self):
        """Risk level must be one of the valid values."""
        img_bytes = make_test_image()
        response = client.post(
            "/predict",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        data = response.json()
        assert data["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

    def test_predict_processing_time_positive(self):
        """Processing time must be positive."""
        img_bytes = make_test_image()
        response = client.post(
            "/predict",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        data = response.json()
        assert data["processing_time_ms"] > 0

    def test_predict_accepts_png(self):
        """POST /predict with a PNG image should return 200."""
        arr = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        pil = Image.fromarray(arr)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")

        response = client.post(
            "/predict",
            files={"file": ("frame.png", buf.getvalue(), "image/png")},
        )
        assert response.status_code == 200

    def test_predict_empty_file_returns_400(self):
        """Uploading an empty file should return 400."""
        response = client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert response.status_code == 400

    def test_predict_response_time_under_10s(self):
        """Prediction must complete within 10 seconds on CPU."""
        img_bytes = make_test_image()
        start = time.time()
        response = client.post(
            "/predict",
            files={"file": ("frame.jpg", img_bytes, "image/jpeg")},
        )
        elapsed = time.time() - start
        assert response.status_code == 200
        assert elapsed < 10.0, f"Prediction took too long: {elapsed:.2f}s"


# ── Base64 Predict Endpoint Tests ─────────────────────────────────────────────
class TestPredictBase64Endpoint:
    def test_predict_base64_accepts_data_url(self):
        """POST /predict-base64 with a base64 data-URL should return 200."""
        img_bytes = make_test_image()
        b64 = base64.b64encode(img_bytes).decode()
        data_url = f"data:image/jpeg;base64,{b64}"

        response = client.post(
            "/predict-base64",
            data={"image_b64": data_url},
        )
        assert response.status_code == 200

    def test_predict_base64_accepts_raw_base64(self):
        """POST /predict-base64 with raw base64 (no prefix) should return 200."""
        img_bytes = make_test_image()
        b64 = base64.b64encode(img_bytes).decode()

        response = client.post(
            "/predict-base64",
            data={"image_b64": b64},
        )
        assert response.status_code == 200


# ── Preprocessing Tests ────────────────────────────────────────────────────────
class TestPreprocessing:
    def test_preprocess_random_frame(self):
        """preprocess_frame should not crash on random input."""
        import cv2
        from preprocessing import preprocess_frame

        arr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        faces, count, tensor = preprocess_frame(arr)

        assert isinstance(faces, list)
        assert isinstance(count, int)
        assert count >= 0

    def test_preprocess_returns_tensor_when_face_found(self):
        """When a face is detected, tensor should be non-None."""
        import cv2
        from preprocessing import preprocess_frame

        # This test is environment-dependent — skip if no face detected
        arr = np.random.randint(100, 200, (480, 640, 3), dtype=np.uint8)
        faces, count, tensor = preprocess_frame(arr)

        if count > 0:
            assert tensor is not None
            assert tensor.shape[0] == 1   # batch dim
            assert tensor.shape[1] == 3   # channels

    def test_frame_quality_check(self):
        """frame_quality_check should return the expected keys."""
        from preprocessing import frame_quality_check

        arr = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        result = frame_quality_check(arr)

        assert "is_acceptable" in result
        assert "blur_score"    in result
        assert "brightness"    in result
        assert "contrast"      in result
        assert isinstance(result["is_acceptable"], bool)


# ── Image Utility Tests ────────────────────────────────────────────────────────
class TestImageUtils:
    def test_numpy_to_base64_roundtrip(self):
        """numpy → base64 → numpy should be lossless enough."""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))
        from image_utils import numpy_to_base64, base64_to_numpy
        import cv2

        arr = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
        b64 = numpy_to_base64(arr)
        assert b64.startswith("data:image/")

        decoded = base64_to_numpy(b64)
        assert decoded is not None
        assert decoded.shape[:2] == arr.shape[:2]

    def test_resize_keep_aspect(self):
        """resize_keep_aspect should not upscale."""
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'utils'))
        from image_utils import resize_keep_aspect

        arr = np.zeros((100, 200, 3), dtype=np.uint8)
        resized = resize_keep_aspect(arr, max_width=320, max_height=320)
        # Image is already smaller — should be returned as-is
        assert resized.shape == arr.shape
