"""Shared utility functions for the detection pipeline."""

import time
import cv2
import numpy as np
from typing import List


class FPSCounter:
    """Rolling-window FPS counter."""

    def __init__(self, window: int = 30):
        self._timestamps: List[float] = []
        self._window = window

    def tick(self) -> float:
        now = time.monotonic()
        self._timestamps.append(now)
        if len(self._timestamps) > self._window:
            self._timestamps.pop(0)
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    """Overlay FPS counter on the top-left corner of a frame."""
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame
