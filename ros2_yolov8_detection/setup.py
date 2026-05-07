from setuptools import setup, find_packages
import os
from glob import glob

PACKAGE_NAME = "ros2_yolov8_detection"

setup(
    name=PACKAGE_NAME,
    version="1.0.0",
    packages=find_packages(),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE_NAME}"]),
        (f"share/{PACKAGE_NAME}", ["package.xml"]),
        (f"share/{PACKAGE_NAME}/launch", glob("launch/*.launch.py")),
        (f"share/{PACKAGE_NAME}/config", glob("config/*.yaml")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Your Name",
    maintainer_email="your@email.com",
    description="Real-time YOLOv8 object detection as a ROS 2 perception node",
    license="MIT",
    entry_points={
        "console_scripts": [
            "detection_node = ros2_yolov8_detection.detection_node:main",
        ],
    },
)
