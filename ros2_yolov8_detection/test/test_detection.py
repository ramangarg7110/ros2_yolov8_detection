"""
Unit tests for YOLOv8Detector and utility functions.
Run with: pytest test/
"""

import numpy as np
import pytest
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ros2_yolov8_detection.yolo_detector import Detection
from ros2_yolov8_detection.utils import FPSCounter, resize_with_aspect


# ─── Detection dataclass ────────────────────────────────────────────────────

class TestDetection:
    def test_center_calculated_correctly(self):
        det = Detection(class_id=0, class_name="person", confidence=0.9, bbox=(10, 20, 110, 120))
        assert det.center == (60, 70)

    def test_width_height(self):
        det = Detection(class_id=0, class_name="car", confidence=0.8, bbox=(0, 0, 200, 100))
        assert det.width == 200
        assert det.height == 100

    def test_confidence_stored(self):
        det = Detection(class_id=1, class_name="cat", confidence=0.75, bbox=(5, 5, 50, 50))
        assert det.confidence == pytest.approx(0.75)


# ─── FPSCounter ─────────────────────────────────────────────────────────────

class TestFPSCounter:
    def test_initial_fps_is_zero(self):
        counter = FPSCounter()
        assert counter.tick() == 0.0

    def test_fps_positive_after_ticks(self):
        import time
        counter = FPSCounter(window=5)
        for _ in range(5):
            counter.tick()
            time.sleep(0.01)
        fps = counter.tick()
        assert fps > 0.0

    def test_window_capped(self):
        counter = FPSCounter(window=3)
        for _ in range(10):
            counter.tick()
        assert len(counter._timestamps) <= 3


# ─── resize_with_aspect ─────────────────────────────────────────────────────

class TestResizeWithAspect:
    def test_output_shape_matches_target(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        resized, scale, (pl, pt) = resize_with_aspect(frame, 416, 416)
        assert resized.shape == (416, 416, 3)

    def test_scale_is_positive(self):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        _, scale, _ = resize_with_aspect(frame, 640, 640)
        assert scale > 0.0

    def test_padding_is_non_negative(self):
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        _, _, (pl, pt) = resize_with_aspect(frame, 300, 300)
        assert pl >= 0
        assert pt >= 0
