"""Shared utility functions for the detection pipeline."""

import time
import cv2
import numpy as np
from typing import List, Tuple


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


def resize_with_aspect(
    frame: np.ndarray,
    target_width: int,
    target_height: int,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """
    Resize frame preserving aspect ratio with letterboxing.

    Returns:
        resized frame, scale factor, (pad_left, pad_top)
    """
    h, w = frame.shape[:2]
    scale = min(target_width / w, target_height / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((target_height, target_width, 3), 114, dtype=np.uint8)
    pad_left = (target_width - new_w) // 2
    pad_top = (target_height - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized

    return canvas, scale, (pad_left, pad_top)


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
