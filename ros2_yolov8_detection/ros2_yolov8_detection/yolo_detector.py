"""
YOLOv8 Detector Module
Wraps Ultralytics YOLOv8 for inference with configurable thresholds,
plus optional multi-object tracking with ByteTrack.
"""

import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class Detection:
    """Represents a single object detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    center: Tuple[int, int] = field(init=False)
    # Same number = same object across frames. None when tracking is off.
    track_id: Optional[int] = None

    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


class YOLOv8Detector:
    """
    YOLOv8 object detector wrapper.

    Args:
        model_path (str): Path to YOLOv8 weights (.pt file).
        confidence_threshold (float): Minimum confidence to keep a detection.
        iou_threshold (float): IoU threshold for NMS.
        device (str): Inference device ('cpu', 'cuda', 'cuda:0', etc.).
        track_buffer (int): How many frames track() remembers an object it can
            no longer see before giving up on its ID.
    """

    # track() also looks at weak detections down to this score, but only to
    # continue an object it already knows, never to start a new one.
    TRACK_LOW_THRESHOLD = 0.1

    COCO_CLASSES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    # Bright BGR colors, so the black label text stays readable on all of them.
    TRACK_COLORS = [
        (0, 255, 0), (0, 200, 255), (255, 200, 0), (200, 130, 255),
        (0, 255, 255), (255, 160, 120), (120, 160, 255), (180, 255, 120),
    ]

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: str = "auto",
        track_buffer: int = 30,
    ):
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self._track_floor = min(self.TRACK_LOW_THRESHOLD, confidence_threshold)

        # Ultralytics only accepts tracker settings as a YAML file, so write one.
        # The folder is deleted automatically along with this detector.
        self._tracker_dir = tempfile.TemporaryDirectory(prefix="yolo_tracker_")
        self._tracker_config = Path(self._tracker_dir.name) / "bytetrack.yaml"
        self._tracker_config.write_text(
            "tracker_type: bytetrack\n"
            f"track_high_thresh: {confidence_threshold}\n"
            f"track_low_thresh: {self._track_floor}\n"
            f"new_track_thresh: {confidence_threshold}\n"
            f"track_buffer: {track_buffer}\n"
            "match_thresh: 0.8\n"
            "fuse_score: true\n"
        )

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = YOLO(model_path)
        self.model.to(self.device)
        print(f"[YOLOv8Detector] Loaded model from '{model_path}' on '{self.device}'")

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame.

        Args:
            frame: OpenCV BGR image (H x W x 3).

        Returns:
            List of Detection objects.
        """
        results = self.model.predict(
            source=frame,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )
        return self._to_detections(results)

    def track(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect objects and give each one an ID that persists across frames.

        Call this once per frame, in order, on a single video stream: the
        tracker remembers what it saw in earlier calls.
        Don't mix it with detect() on the same detector: on some Ultralytics
        versions the tracker then stays active inside detect() as well.

        An object that is already being tracked is kept even when its score
        drops below confidence_threshold (e.g. it is partly hidden). A new
        object must reach confidence_threshold, and is usually reported from
        the second frame it appears in, which filters out one-frame flickers.

        Args:
            frame: OpenCV BGR image (H x W x 3).

        Returns:
            List of Detection objects with track_id set.
        """
        results = self.model.track(
            source=frame,
            conf=self._track_floor,
            iou=self.iou_threshold,
            tracker=str(self._tracker_config),
            persist=True,  # keep the tracker's memory between calls
            verbose=False,
        )
        # Some Ultralytics versions return the raw, ID-less boxes when nothing
        # is being tracked. Those include weak guesses, so drop them.
        return [det for det in self._to_detections(results) if det.track_id is not None]

    def _to_detections(self, results) -> List[Detection]:
        """Convert Ultralytics results to a list of Detection objects."""
        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = self.COCO_CLASSES[cls_id] if cls_id < len(self.COCO_CLASSES) else str(cls_id)
                track_id = int(box.id[0]) if box.id is not None else None

                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        track_id=track_id,
                    )
                )

        return detections

    def draw_detections(self, frame: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """
        Overlay bounding boxes and labels on a frame.

        Tracked objects show their ID and keep one color per ID.

        Args:
            frame: Original BGR image.
            detections: List of Detection objects.

        Returns:
            Annotated BGR image.
        """
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            label = f"{det.class_name} {det.confidence:.2f}"
            color = (0, 255, 0)
            if det.track_id is not None:
                label = f"#{det.track_id} {label}"
                color = self.TRACK_COLORS[det.track_id % len(self.TRACK_COLORS)]

            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Draw label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            top = max(y1, th + 8)  # keep the label visible for boxes at the top edge
            cv2.rectangle(annotated, (x1, top - th - 8), (x1 + tw + 4, top), color, -1)

            # Draw label text
            cv2.putText(
                annotated, label, (x1 + 2, top - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA,
            )

        return annotated
