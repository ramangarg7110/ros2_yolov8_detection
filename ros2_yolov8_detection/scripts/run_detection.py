#!/usr/bin/env python3
"""
Standalone detection script — runs YOLOv8 with object tracking on a webcam or video file.
No ROS 2 required.

Usage:
    python scripts/run_detection.py                      # webcam (index 0)
    python scripts/run_detection.py --source video.mp4
    python scripts/run_detection.py --model yolov8s.pt --conf 0.4
    python scripts/run_detection.py --no-track           # detection only, no IDs
"""

import argparse
import sys
import cv2

sys.path.insert(0, ".")
from ros2_yolov8_detection.yolo_detector import YOLOv8Detector
from ros2_yolov8_detection.utils import FPSCounter, draw_fps


def parse_args():
    parser = argparse.ArgumentParser(description="YOLOv8 standalone detection")
    parser.add_argument("--source", default="0", help="Video source: '0' for webcam, or path to video file")
    parser.add_argument("--model", default="yolov8n.pt", help="YOLOv8 model weights path")
    parser.add_argument("--conf", type=float, default=0.5, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU threshold for NMS")
    parser.add_argument("--device", default="auto", help="Inference device: auto, cpu, cuda")
    parser.add_argument("--no-track", action="store_true", help="Disable object tracking (no persistent IDs)")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV window")
    parser.add_argument("--save", default=None, help="Path to save output video (e.g. out.mp4)")
    return parser.parse_args()


def main():
    args = parse_args()

    detector = YOLOv8Detector(
        model_path=args.model,
        confidence_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
    )
    fps_counter = FPSCounter(window=30)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {args.source}")
        sys.exit(1)

    writer = None
    if args.save:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))

    print("[INFO] Running detection. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of stream.")
            break

        detections = detector.detect(frame) if args.no_track else detector.track(frame)
        annotated = detector.draw_detections(frame, detections)
        fps = fps_counter.tick()
        draw_fps(annotated, fps)

        if writer:
            writer.write(annotated)

        if not args.no_display:
            cv2.imshow("YOLOv8 Detection", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
