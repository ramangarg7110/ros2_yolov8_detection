"""
Unit tests for YOLOv8Detector and utility functions.
Run with: pytest test/
"""

import numpy as np
import pytest
import sys, os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ros2_yolov8_detection.yolo_detector import Detection, YOLOv8Detector
from ros2_yolov8_detection.utils import FPSCounter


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


# ─── Tracking ───────────────────────────────────────────────────────────────
# These use the real ByteTrack code with made-up boxes, so they need no weights.

class FakeYOLO:
    """Stands in for ultralytics.YOLO: real tracker, scripted detections."""

    def __init__(self, *_):
        self.frames = []
        self.tracker = None

    def to(self, device):
        pass

    def track(self, source, conf, tracker, persist, **_):
        from ultralytics.engine.results import Results
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.utils import IterableSimpleNamespace
        import yaml

        if self.tracker is None or not persist:
            with open(tracker) as f:
                args = IterableSimpleNamespace(**yaml.safe_load(f))
            self.tracker = BYTETracker(args)

        rows = [r for r in self.frames.pop(0) if r[4] >= conf]
        boxes = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
        result = Results(source, path="", names={0: "person"}, boxes=boxes)
        tracks = self.tracker.update(result.boxes.cpu().numpy(), source)
        if len(tracks):
            result = result[tracks[:, -1].astype(int)]
            result.update(boxes=torch.as_tensor(tracks[:, :-1], dtype=torch.float32))
        return [result]


def person(x, score=0.9):
    """One detection row: a 50x100 person whose left edge is at x."""
    return [x, 100, x + 50, 200, score, 0]


@pytest.fixture
def run_tracker(monkeypatch):
    """Feed scripted frames to a detector; get back {track_id: center_x} per frame."""
    monkeypatch.setattr("ros2_yolov8_detection.yolo_detector.YOLO", FakeYOLO)

    def run(frames, **kwargs):
        detector = YOLOv8Detector(device="cpu", **kwargs)
        detector.model.frames = list(frames)
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        return [
            {d.track_id: d.center[0] for d in detector.track(image)}
            for _ in range(len(frames))
        ]

    return run


class TestTracking:
    def test_track_id_defaults_to_none(self):
        det = Detection(class_id=0, class_name="person", confidence=0.9, bbox=(0, 0, 10, 10))
        assert det.track_id is None

    def test_moving_objects_keep_their_own_ids(self, run_tracker):
        out = run_tracker([[person(50 + 5 * i), person(500 - 5 * i)] for i in range(10)])
        assert all(len(frame) == 2 for frame in out)
        left = min(out[0], key=out[0].get)
        right = max(out[0], key=out[0].get)
        assert out[-1][left] == pytest.approx(120, abs=5)
        assert out[-1][right] == pytest.approx(480, abs=5)

    def test_same_id_after_short_disappearance(self, run_tracker):
        out = run_tracker([[person(100)]] * 5 + [[]] * 5 + [[person(100)]] * 2)
        assert out[7] == {}
        assert out[-1].keys() == out[0].keys()

    def test_id_dropped_after_track_buffer(self, run_tracker):
        out = run_tracker([[person(100)]] * 5 + [[]] * 5 + [[person(100)]] * 2, track_buffer=2)
        assert len(out[-1]) == 1
        assert out[-1].keys() != out[0].keys()

    def test_weak_detection_continues_known_object(self, run_tracker):
        out = run_tracker([[person(100)]] * 5 + [[person(100, score=0.2)]] * 3)
        assert out[-1].keys() == out[0].keys()

    def test_weak_detection_never_starts_an_object(self, run_tracker):
        out = run_tracker([[person(100, score=0.3)]] * 5)
        assert out == [{}] * 5
