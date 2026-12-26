"""
ROS 2 YOLOv8 Perception Node
Subscribes to a camera topic, runs YOLOv8 inference (with object tracking),
and publishes detection results + annotated image at ~30 FPS.
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2DArray, Detection2D, BoundingBox2D, ObjectHypothesisWithPose
from std_msgs.msg import Header

import cv2
import numpy as np

try:
    from cv_bridge import CvBridge
except ImportError:
    raise ImportError("cv_bridge is required. Install it via: sudo apt install ros-<distro>-cv-bridge")

from .yolo_detector import YOLOv8Detector


class DetectionNode(Node):
    """
    ROS 2 node that wraps YOLOv8 inference as a perception pipeline component.

    Subscriptions:
        /camera/image_raw  (sensor_msgs/Image)

    Publications:
        /detections        (vision_msgs/Detection2DArray)  — track ID in each detection's `id`
        /detections/image  (sensor_msgs/Image)  — annotated frame
    """

    def __init__(self):
        super().__init__("yolov8_detection_node")

        # --- Parameters ---
        self.declare_parameter("model_path", "yolov8n.pt")
        self.declare_parameter("confidence_threshold", 0.5)
        self.declare_parameter("iou_threshold", 0.45)
        self.declare_parameter("device", "auto")
        self.declare_parameter("input_topic", "/camera/image_raw")
        self.declare_parameter("publish_annotated_image", True)
        self.declare_parameter("enable_tracking", True)
        self.declare_parameter("track_buffer", 30)

        model_path = self.get_parameter("model_path").get_parameter_value().string_value
        conf = self.get_parameter("confidence_threshold").get_parameter_value().double_value
        iou = self.get_parameter("iou_threshold").get_parameter_value().double_value
        device = self.get_parameter("device").get_parameter_value().string_value
        input_topic = self.get_parameter("input_topic").get_parameter_value().string_value
        self.publish_annotated = self.get_parameter("publish_annotated_image").get_parameter_value().bool_value
        self.enable_tracking = self.get_parameter("enable_tracking").get_parameter_value().bool_value
        track_buffer = self.get_parameter("track_buffer").get_parameter_value().integer_value

        # --- Detector ---
        self.detector = YOLOv8Detector(
            model_path=model_path,
            confidence_threshold=conf,
            iou_threshold=iou,
            device=device,
            track_buffer=track_buffer,
        )
        self.bridge = CvBridge()

        # --- QoS ---
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        # --- Subscriber ---
        self.subscription = self.create_subscription(
            Image,
            input_topic,
            self.image_callback,
            qos,
        )

        # --- Publishers ---
        self.det_pub = self.create_publisher(Detection2DArray, "/detections", 10)
        if self.publish_annotated:
            self.img_pub = self.create_publisher(Image, "/detections/image", qos)

        # --- FPS tracking ---
        self._frame_count = 0
        self._fps_timer = self.create_timer(5.0, self._log_fps)

        self.get_logger().info(
            f"YOLOv8 Detection Node started | topic={input_topic} | model={model_path} | "
            f"tracking={self.enable_tracking}"
        )

    def image_callback(self, msg: Image):
        """Process incoming image frames."""
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"CvBridge conversion failed: {e}")
            return

        if self.enable_tracking:
            detections = self.detector.track(frame)
        else:
            detections = self.detector.detect(frame)
        self._publish_detections(detections, msg.header)
        self._frame_count += 1

        if self.publish_annotated:
            annotated = self.detector.draw_detections(frame, detections)
            img_msg = self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
            img_msg.header = msg.header
            self.img_pub.publish(img_msg)

    def _publish_detections(self, detections, header: Header):
        """Convert Detection objects to vision_msgs/Detection2DArray and publish."""
        det_array = Detection2DArray()
        det_array.header = header

        for det in detections:
            d = Detection2D()
            d.header = header
            # vision_msgs has a standard field for this; empty means "not tracked"
            d.id = "" if det.track_id is None else str(det.track_id)

            # Bounding box (center + size format for vision_msgs)
            bbox = BoundingBox2D()
            x1, y1, x2, y2 = det.bbox
            bbox.center.position.x = float((x1 + x2) / 2)
            bbox.center.position.y = float((y1 + y2) / 2)
            bbox.size_x = float(x2 - x1)
            bbox.size_y = float(y2 - y1)
            d.bbox = bbox

            # Hypothesis
            hyp = ObjectHypothesisWithPose()
            hyp.hypothesis.class_id = str(det.class_id)
            hyp.hypothesis.score = det.confidence
            d.results.append(hyp)

            det_array.detections.append(d)

        self.det_pub.publish(det_array)

    def _log_fps(self):
        fps = self._frame_count / 5.0
        self.get_logger().info(f"Processing rate: {fps:.1f} FPS")
        self._frame_count = 0


def main(args=None):
    rclpy.init(args=args)
    node = DetectionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
