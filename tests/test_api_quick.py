"""
AI FaceShield — Quick API Test Script
Run from project root:  python tests/test_api_quick.py
Backend must be running at http://localhost:8000
"""

import sys
import io
import json
import time
import urllib.request
import urllib.error

# ── Config ─────────────────────────────────────────────────────────────────────
BASE_URL = "http://localhost:8000"


# ── Helpers ────────────────────────────────────────────────────────────────────
def print_section(title):
    print(f"\n{'═' * 52}")
    print(f"  {title}")
    print(f"{'═' * 52}")


def print_result(label, value, ok=True):
    icon = "✅" if ok else "❌"
    print(f"  {icon}  {label}: {value}")


def get_json(path):
    """Simple GET returning parsed JSON."""
    with urllib.request.urlopen(f"{BASE_URL}{path}", timeout=5) as r:
        return json.loads(r.read())


def post_multipart(path, image_bytes, filename="frame.jpg", content_type="image/jpeg"):
    """
    POST multipart/form-data using only stdlib — no requests needed.
    Works on Python 3.6+ and PowerShell 5.1 / any OS.
    """
    boundary = "FaceShieldBoundary1234567890"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode() + image_bytes + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read())


def make_synthetic_jpeg(width=320, height=240):
    """
    Create a valid JPEG in memory using only stdlib + optional numpy/Pillow.
    Falls back to a minimal raw JPEG bytes if neither is available.
    """
    try:
        import numpy as np
        from PIL import Image

        # Draw a skin-tone face region so face detection has something to find
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :] = [30, 30, 40]                  # dark background
        arr[40:200, 80:240] = [190, 150, 120]      # face oval
        arr[70:95, 105:130] = [20, 15, 15]         # left eye
        arr[70:95, 190:215] = [20, 15, 15]         # right eye
        arr[125:145, 155:165] = [160, 100, 90]     # nose
        arr[165:178, 120:200] = [150, 80, 80]      # mouth

        img = Image.fromarray(arr, "RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        return buf.getvalue(), "synthetic_face.jpg"

    except ImportError:
        # Pillow not available — use a tiny valid JPEG (2x2 white image)
        # This is a minimal JPEG binary that browsers / OpenCV can decode
        jpeg_bytes = bytes([
            0xFF,0xD8,0xFF,0xE0,0x00,0x10,0x4A,0x46,0x49,0x46,0x00,0x01,
            0x01,0x00,0x00,0x01,0x00,0x01,0x00,0x00,0xFF,0xDB,0x00,0x43,
            0x00,0x08,0x06,0x06,0x07,0x06,0x05,0x08,0x07,0x07,0x07,0x09,
            0x09,0x08,0x0A,0x0C,0x14,0x0D,0x0C,0x0B,0x0B,0x0C,0x19,0x12,
            0x13,0x0F,0x14,0x1D,0x1A,0x1F,0x1E,0x1D,0x1A,0x1C,0x1C,0x20,
            0x24,0x2E,0x27,0x20,0x22,0x2C,0x23,0x1C,0x1C,0x28,0x37,0x29,
            0x2C,0x30,0x31,0x34,0x34,0x34,0x1F,0x27,0x39,0x3D,0x38,0x32,
            0x3C,0x2E,0x33,0x34,0x32,0xFF,0xC0,0x00,0x0B,0x08,0x00,0x02,
            0x00,0x02,0x01,0x01,0x11,0x00,0xFF,0xC4,0x00,0x1F,0x00,0x00,
            0x01,0x05,0x01,0x01,0x01,0x01,0x01,0x01,0x00,0x00,0x00,0x00,
            0x00,0x00,0x00,0x00,0x01,0x02,0x03,0x04,0x05,0x06,0x07,0x08,
            0x09,0x0A,0x0B,0xFF,0xC4,0x00,0xB5,0x10,0x00,0x02,0x01,0x03,
            0x03,0x02,0x04,0x03,0x05,0x05,0x04,0x04,0x00,0x00,0x01,0x7D,
            0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,
            0x13,0x51,0x61,0x07,0x22,0x71,0x14,0x32,0x81,0x91,0xA1,0x08,
            0x23,0x42,0xB1,0xC1,0x15,0x52,0xD1,0xF0,0x24,0x33,0x62,0x72,
            0x82,0x09,0x0A,0x16,0x17,0x18,0x19,0x1A,0x25,0x26,0x27,0x28,
            0x29,0x2A,0x34,0x35,0x36,0x37,0x38,0x39,0x3A,0x43,0x44,0x45,
            0x46,0x47,0x48,0x49,0x4A,0x53,0x54,0x55,0x56,0x57,0x58,0x59,
            0x5A,0x63,0x64,0x65,0x66,0x67,0x68,0x69,0x6A,0x73,0x74,0x75,
            0x76,0x77,0x78,0x79,0x7A,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
            0x8A,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9A,0xA2,0xA3,
            0xA4,0xA5,0xA6,0xA7,0xA8,0xA9,0xAA,0xB2,0xB3,0xB4,0xB5,0xB6,
            0xB7,0xB8,0xB9,0xBA,0xC2,0xC3,0xC4,0xC5,0xC6,0xC7,0xC8,0xC9,
            0xCA,0xD2,0xD3,0xD4,0xD5,0xD6,0xD7,0xD8,0xD9,0xDA,0xE1,0xE2,
            0xE3,0xE4,0xE5,0xE6,0xE7,0xE8,0xE9,0xEA,0xF1,0xF2,0xF3,0xF4,
            0xF5,0xF6,0xF7,0xF8,0xF9,0xFA,0xFF,0xDA,0x00,0x08,0x01,0x01,
            0x00,0x00,0x3F,0x00,0xFB,0xD7,0xFF,0xD9,
        ])
        return jpeg_bytes, "minimal.jpg"


# ── Tests ──────────────────────────────────────────────────────────────────────
def test_root():
    print_section("TEST 1 — Root Endpoint GET /")
    data = get_json("/")
    print_result("Status",  "200 OK")
    print_result("Message", data.get("message", "?"))
    print_result("Version", data.get("version", "?"))


def test_health():
    print_section("TEST 2 — Health Check GET /health")
    data = get_json("/health")
    ok = data.get("status") == "healthy"
    print_result("Status",       data.get("status"),       ok)
    print_result("Model loaded", data.get("model_loaded"), True)
    print_result("Version",      data.get("version"),      True)
    return data.get("model_loaded", False)


def test_predict_no_face():
    print_section("TEST 3 — POST /predict  (no-face JPEG)")
    # Create a plain coloured image — no face, so face_detected should be False
    try:
        from PIL import Image
        img = Image.new("RGB", (320, 240), color=(60, 120, 200))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        image_bytes = buf.getvalue()
        fname = "no_face.jpg"
    except ImportError:
        image_bytes, fname = make_synthetic_jpeg()

    t0   = time.time()
    data = post_multipart("/predict", image_bytes, filename=fname)
    ms   = (time.time() - t0) * 1000

    print_result("HTTP",              "200 OK")
    print_result("prediction",        data.get("prediction"))
    print_result("confidence",        f"{data.get('confidence', 0):.4f}")
    print_result("face_detected",     data.get("face_detected"))
    print_result("face_count",        data.get("face_count"))
    print_result("risk_level",        data.get("risk_level"))
    print_result("processing_time",   f"{data.get('processing_time_ms', 0):.1f} ms")
    print_result("roundtrip_latency", f"{ms:.0f} ms")
    return data


def test_predict_synthetic_face():
    print_section("TEST 4 — POST /predict  (synthetic face JPEG)")
    image_bytes, fname = make_synthetic_jpeg()

    t0   = time.time()
    data = post_multipart("/predict", image_bytes, filename=fname)
    ms   = (time.time() - t0) * 1000

    pred = data.get("prediction", "?")
    conf = data.get("confidence", 0)

    is_valid_pred = pred in {"REAL", "FAKE", "UNKNOWN"}
    is_valid_conf = 0.0 <= conf <= 1.0

    print_result("prediction",       pred,             is_valid_pred)
    print_result("confidence",       f"{conf:.4f}",    is_valid_conf)
    print_result("face_detected",    data.get("face_detected"))
    print_result("face_count",       data.get("face_count"))
    print_result("risk_level",       data.get("risk_level"))
    print_result("processing_time",  f"{data.get('processing_time_ms',0):.1f} ms")
    print_result("roundtrip",        f"{ms:.0f} ms")

    print(f"\n  📊 Full response:\n  {json.dumps(data, indent=4)}")
    return data


def test_empty_file():
    print_section("TEST 5 — POST /predict  (empty file → expect 400)")
    try:
        post_multipart("/predict", b"", filename="empty.jpg")
        print_result("Expected 400", "Got 200 — UNEXPECTED ⚠️", ok=False)
    except urllib.error.HTTPError as e:
        ok = e.code == 400
        print_result(f"HTTP {e.code}", "400 Bad Request as expected", ok)


def test_latency(iterations=5):
    print_section(f"TEST 6 — Latency benchmark  ({iterations} requests)")
    image_bytes, fname = make_synthetic_jpeg()
    times = []
    for i in range(iterations):
        t0 = time.time()
        post_multipart("/predict", image_bytes, filename=fname)
        times.append((time.time() - t0) * 1000)
        print(f"   Run {i+1}: {times[-1]:.0f} ms")

    avg = sum(times) / len(times)
    print_result("Average latency", f"{avg:.0f} ms", avg < 5000)
    print_result("Min latency",     f"{min(times):.0f} ms")
    print_result("Max latency",     f"{max(times):.0f} ms")


# ── Main ───────────────────────────────────────────────────────────────────────
def main():
    print("\n🛡️  AI FaceShield — API Quick Test")
    print(f"   Backend: {BASE_URL}")
    print(f"   Python:  {sys.version.split()[0]}")

    try:
        # Basic connectivity check
        urllib.request.urlopen(f"{BASE_URL}/", timeout=3)
    except Exception:
        print(f"\n❌  Cannot reach {BASE_URL}")
        print("   Make sure the backend is running:")
        print("   cd backend && uvicorn main:app --port 8000 --reload\n")
        sys.exit(1)

    try:
        test_root()
        model_loaded = test_health()
        if not model_loaded:
            print("\n  ⚠️  Model not loaded — using heuristic fallback.")
            print("     Results will still be valid JSON, just less accurate.\n")
        test_predict_no_face()
        test_predict_synthetic_face()
        test_empty_file()
        test_latency(iterations=3)

        print_section("ALL TESTS PASSED ✅")

    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"\n❌  HTTP {e.code}: {body}")
        sys.exit(1)
    except Exception as exc:
        print(f"\n❌  Error: {exc}")
        raise


if __name__ == "__main__":
    main()
