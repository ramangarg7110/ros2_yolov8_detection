"""
Launch file for the YOLOv8 detection node.

Usage:
    ros2 launch ros2_yolov8_detection detection.launch.py
    ros2 launch ros2_yolov8_detection detection.launch.py model_path:=yolov8s.pt
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # --- Arguments ---
        DeclareLaunchArgument("model_path",            default_value="yolov8n.pt"),
        DeclareLaunchArgument("confidence_threshold",  default_value="0.5"),
        DeclareLaunchArgument("iou_threshold",         default_value="0.45"),
        DeclareLaunchArgument("device",                default_value="auto"),
        DeclareLaunchArgument("input_topic",           default_value="/camera/image_raw"),
        DeclareLaunchArgument("publish_annotated_image", default_value="true"),
        DeclareLaunchArgument("enable_tracking",       default_value="true"),
        DeclareLaunchArgument("track_buffer",          default_value="30"),

        # --- Node ---
        Node(
            package="ros2_yolov8_detection",
            executable="detection_node",
            name="yolov8_detection_node",
            output="screen",
            parameters=[{
                "model_path":             LaunchConfiguration("model_path"),
                "confidence_threshold":   LaunchConfiguration("confidence_threshold"),
                "iou_threshold":          LaunchConfiguration("iou_threshold"),
                "device":                 LaunchConfiguration("device"),
                "input_topic":            LaunchConfiguration("input_topic"),
                "publish_annotated_image": LaunchConfiguration("publish_annotated_image"),
                "enable_tracking":        LaunchConfiguration("enable_tracking"),
                "track_buffer":           LaunchConfiguration("track_buffer"),
            }],
        ),
    ])
