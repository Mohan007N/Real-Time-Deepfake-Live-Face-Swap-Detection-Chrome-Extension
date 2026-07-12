 """
AI FaceShield - Realtime Detection Engine
==========================================
Standalone real-time deepfake detection engine that reads frames from
webcam or video file and performs continuous inference.

Can be used:
- As a standalone test harness (python realtime_engine.py)
- Imported by the backend for frame-rate management

Author: AI FaceShield Team
"""

import time
import logging
import threading
import queue
from dataclasses import dataclass, field
from typing import Optional, Callable

import cv2
import numpy as np

logger = logging.getLogger("ai_faceshield.realtime")


# ─── Data Structures ───────────────────────────────────────────────────────────

@dataclass
class DetectionResult:
    """Single detection result from one frame analysis."""
    timestamp: float
    prediction: str            # "REAL" | "FAKE" | "UNKNOWN"
    confidence: float          # 0.0 – 1.0
    face_count: int
    face_detected: bool
    risk_level: str            # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL"
    processing_time_ms: float
    frame_number: int


@dataclass
class DetectionStats:
    """Accumulated statistics across a detection session."""
    total_frames: int = 0
    fake_frames: int = 0
    real_frames: int = 0
    unknown_frames: int = 0
    avg_confidence: float = 0.0
    max_fake_confidence: float = 0.0
    session_start: float = field(default_factory=time.time)
    alerts_triggered: int = 0

    @property
    def fake_ratio(self) -> float:
        if self.total_frames == 0:
            return 0.0
        return self.fake_frames / self.total_frames

    @property
    def session_duration(self) -> float:
        return time.time() - self.session_start


# ─── Realtime Engine ──────────────────────────────────────────────────────────

class RealtimeDetectionEngine:
    """
    Thread-safe real-time deepfake detection engine.

    Captures frames from webcam at a configurable interval, runs
    deepfake inference, and provides results via callback or queue.

    Usage:
        engine = RealtimeDetectionEngine(fps=1.0)
        engine.set_callback(my_callback)
        engine.start()
        # ... later ...
        engine.stop()
    """

    def __init__(
        self,
        camera_index: int = 0,
        detection_fps: float = 1.0,
        alert_threshold: float = 0.90,
    ):
        """
        Initialise the detection engine.

        Args:
            camera_index: OpenCV camera index (0 = default webcam)
            detection_fps: How many frames per second to analyse
            alert_threshold: Confidence threshold for triggering alerts
        """
        self.camera_index = camera_index
        self.detection_fps = detection_fps
        self.frame_interval = 1.0 / detection_fps
        self.alert_threshold = alert_threshold

        self._cap: Optional[cv2.VideoCapture] = None
        self._running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._analysis_thread: Optional[threading.Thread] = None

        self._frame_queue: queue.Queue = queue.Queue(maxsize=5)
        self._result_queue: queue.Queue = queue.Queue(maxsize=100)
        self._callback: Optional[Callable[[DetectionResult], None]] = None

        self.stats = DetectionStats()
        self._frame_counter = 0
        self._lock = threading.Lock()

        # Deferred import to avoid circular dependency
        self._detector = None
        self._preprocess = None

    # ── Setup ────────────────────────────────────────────────────────────────

    def _load_inference_components(self):
        """Lazily load model and preprocessing modules."""
        try:
            from model import DeepfakeDetector
            from preprocessing import preprocess_frame

            self._preprocess = preprocess_frame
            self._detector = DeepfakeDetector()
            self._detector.load_model()
            logger.info("✅ Inference components loaded for realtime engine.")
        except Exception as exc:
            logger.error(f"❌ Failed to load inference components: {exc}")
            self._detector = None
            self._preprocess = None

    def set_callback(self, callback: Callable[[DetectionResult], None]):
        """Register a callback that fires on every detection result."""
        self._callback = callback

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self, source: Optional[str] = None):
        """
        Start real-time detection.

        Args:
            source: Optional video file path. If None, uses webcam.
        """
        if self._running:
            logger.warning("Engine is already running.")
            return

        # Load inference components
        self._load_inference_components()

        # Open capture source
        cap_source = source if source is not None else self.camera_index
        self._cap = cv2.VideoCapture(cap_source)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open capture source: {cap_source}")

        # Configure capture
        if source is None:  # Webcam
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        self._running = True
        self.stats = DetectionStats()  # Reset stats
        self._frame_counter = 0

        # Start threads
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True, name="FaceShield-Capture"
        )
        self._analysis_thread = threading.Thread(
            target=self._analysis_loop, daemon=True, name="FaceShield-Analysis"
        )

        self._capture_thread.start()
        self._analysis_thread.start()

        logger.info(
            f"🎬 Detection engine started | Source: {cap_source} | "
            f"Rate: {self.detection_fps} FPS | Threshold: {self.alert_threshold}"
        )

    def stop(self):
        """Stop the detection engine and release resources."""
        logger.info("🛑 Stopping detection engine ...")
        self._running = False

        if self._capture_thread:
            self._capture_thread.join(timeout=3.0)
        if self._analysis_thread:
            self._analysis_thread.join(timeout=3.0)

        if self._cap:
            self._cap.release()
            self._cap = None

        logger.info("✅ Detection engine stopped.")
        self._log_session_summary()

    # ── Internal Loops ───────────────────────────────────────────────────────

    def _capture_loop(self):
        """Continuously read frames and enqueue them for analysis."""
        last_capture_time = 0.0

        while self._running:
            now = time.time()

            if now - last_capture_time < self.frame_interval:
                time.sleep(0.01)
                continue

            if self._cap is None or not self._cap.isOpened():
                break

            ret, frame = self._cap.read()
            if not ret:
                logger.warning("⚠️  Failed to read frame — source may have ended.")
                time.sleep(0.1)
                continue

            # Drop frame if queue is full (prevent backlog)
            try:
                self._frame_queue.put_nowait((frame, now))
                last_capture_time = now
                with self._lock:
                    self._frame_counter += 1
            except queue.Full:
                pass  # Drop frame — analysis is busy

    def _analysis_loop(self):
        """Dequeue frames and run deepfake inference."""
        while self._running:
            try:
                frame, timestamp = self._frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            result = self._analyse_frame(frame, timestamp)

            # Update statistics
            self._update_stats(result)

            # Fire callback
            if self._callback:
                try:
                    self._callback(result)
                except Exception as exc:
                    logger.error(f"Callback error: {exc}")

            # Enqueue result
            try:
                self._result_queue.put_nowait(result)
            except queue.Full:
                self._result_queue.get_nowait()  # Remove oldest
                self._result_queue.put_nowait(result)

    def _analyse_frame(self, frame: np.ndarray, timestamp: float) -> DetectionResult:
        """Run full inference on a single frame."""
        start_ts = time.perf_counter()
        frame_num = self._frame_counter

        prediction = "UNKNOWN"
        confidence = 0.0
        face_detected = False
        face_count = 0
        risk_level = "LOW"

        try:
            if self._preprocess and self._detector and self._detector.model_ready:
                faces, face_count, tensor = self._preprocess(frame)

                if face_count > 0 and tensor is not None:
                    face_detected = True
                    prediction, confidence = self._detector.predict(tensor)

                    # Determine risk level
                    if prediction == "FAKE":
                        if confidence >= 0.90:
                            risk_level = "CRITICAL"
                        elif confidence >= 0.70:
                            risk_level = "HIGH"
                        else:
                            risk_level = "MEDIUM"
                    else:
                        risk_level = "LOW"
            else:
                # No model — just check for faces
                from preprocessing import detect_faces
                faces = detect_faces(frame)
                face_count = len(faces)
                face_detected = face_count > 0

        except Exception as exc:
            logger.error(f"Analysis error on frame {frame_num}: {exc}")

        elapsed_ms = (time.perf_counter() - start_ts) * 1000

        return DetectionResult(
            timestamp=timestamp,
            prediction=prediction,
            confidence=round(confidence, 4),
            face_count=face_count,
            face_detected=face_detected,
            risk_level=risk_level,
            processing_time_ms=round(elapsed_ms, 2),
            frame_number=frame_num,
        )

    def _update_stats(self, result: DetectionResult):
        """Update session-level statistics with a new result."""
        self.stats.total_frames += 1

        if result.prediction == "FAKE":
            self.stats.fake_frames += 1
            self.stats.max_fake_confidence = max(
                self.stats.max_fake_confidence, result.confidence
            )
            if result.confidence >= self.alert_threshold:
                self.stats.alerts_triggered += 1
        elif result.prediction == "REAL":
            self.stats.real_frames += 1
        else:
            self.stats.unknown_frames += 1

        # Cumulative moving average for confidence
        n = self.stats.total_frames
        self.stats.avg_confidence = (
            (self.stats.avg_confidence * (n - 1) + result.confidence) / n
        )

    def _log_session_summary(self):
        """Log end-of-session statistics."""
        s = self.stats
        logger.info(
            f"\n{'='*50}\n"
            f"  SESSION SUMMARY\n"
            f"{'='*50}\n"
            f"  Duration:      {s.session_duration:.1f}s\n"
            f"  Total frames:  {s.total_frames}\n"
            f"  REAL frames:   {s.real_frames}\n"
            f"  FAKE frames:   {s.fake_frames} ({s.fake_ratio:.1%})\n"
            f"  Avg confidence:{s.avg_confidence:.3f}\n"
            f"  Max fake conf: {s.max_fake_confidence:.3f}\n"
            f"  Alerts fired:  {s.alerts_triggered}\n"
            f"{'='*50}"
        )

    # ── Public Query Methods ─────────────────────────────────────────────────

    def get_latest_result(self) -> Optional[DetectionResult]:
        """Get the most recent detection result (non-blocking)."""
        try:
            # Drain queue to get the latest
            result = None
            while True:
                result = self._result_queue.get_nowait()
        except queue.Empty:
            return result

    def get_all_results(self) -> list:
        """Drain and return all pending results."""
        results = []
        try:
            while True:
                results.append(self._result_queue.get_nowait())
        except queue.Empty:
            pass
        return results

    @property
    def is_running(self) -> bool:
        return self._running


# ─── Standalone Demo ──────────────────────────────────────────────────────────

def demo_callback(result: DetectionResult):
    """Demo callback that prints results to console."""
    icon = "✅" if result.prediction == "REAL" else ("⚠️" if result.prediction == "FAKE" else "❓")
    print(
        f"{icon} Frame #{result.frame_number:04d} | "
        f"{result.prediction:<7} | "
        f"Conf: {result.confidence:.3f} | "
        f"Risk: {result.risk_level:<8} | "
        f"Faces: {result.face_count} | "
        f"{result.processing_time_ms:.1f}ms"
    )


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO)

    engine = RealtimeDetectionEngine(
        camera_index=0,
        detection_fps=1.0,
        alert_threshold=0.90,
    )
    engine.set_callback(demo_callback)

    print("🎬 AI FaceShield — Realtime Engine Demo")
    print("Press Ctrl+C to stop.\n")

    try:
        engine.start()
        while engine.is_running:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n\nStopping ...")
    finally:
        engine.stop()
