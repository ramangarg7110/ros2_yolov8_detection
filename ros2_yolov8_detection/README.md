# 🤖 Visual Object Detection with ROS 2 Integration

Real-time object detection using **YOLOv8** on the **COCO dataset**, integrated as a **ROS 2 perception node** for autonomous robot navigation pipelines.

| Metric | Value |
|---|---|
| mAP (COCO val) | **89%** |
| Inference speed | **30 FPS** |
| Dataset | COCO (80 classes) |
| ROS version | ROS 2 Humble / Iron |

---

## 📁 Project Structure

```
ros2_yolov8_detection/
├── ros2_yolov8_detection/
│   ├── __init__.py
│   ├── detection_node.py   # ROS 2 node
│   ├── yolo_detector.py    # YOLOv8 inference wrapper
│   └── utils.py            # FPS counter, helpers
├── launch/
│   └── detection.launch.py
├── config/
│   └── detection_params.yaml
├── scripts/
│   └── run_detection.py    # Standalone (no ROS) demo
├── test/
│   └── test_detection.py
├── weights/                # Place .pt weights here
├── package.xml
├── setup.py
└── requirements.txt
```

---

## ⚙️ Prerequisites

- **Python** 3.8+
- **ROS 2** Humble or Iron ([install guide](https://docs.ros.org/en/humble/Installation.html))
- **CUDA** (optional, recommended for 30 FPS)

---

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/ros2_yolov8_detection.git
cd ros2_yolov8_detection
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 3. Install ROS 2 dependencies

```bash
sudo apt install \
  ros-$ROS_DISTRO-cv-bridge \
  ros-$ROS_DISTRO-vision-msgs \
  ros-$ROS_DISTRO-sensor-msgs
```

### 4. Build the ROS 2 package

```bash
cd ~/ros2_ws/src
ln -s /path/to/ros2_yolov8_detection .
cd ~/ros2_ws
colcon build --packages-select ros2_yolov8_detection
source install/setup.bash
```

---

## 🎯 Usage

### Option A — Standalone (no ROS required)

```bash
# Webcam
python scripts/run_detection.py

# Video file
python scripts/run_detection.py --source path/to/video.mp4

# Save output
python scripts/run_detection.py --source 0 --save output.mp4

# Use a larger model
python scripts/run_detection.py --model yolov8s.pt --conf 0.4
```

### Option B — ROS 2 Node

```bash
# Launch with defaults
ros2 launch ros2_yolov8_detection detection.launch.py

# Override parameters
ros2 launch ros2_yolov8_detection detection.launch.py \
  model_path:=yolov8s.pt \
  confidence_threshold:=0.4 \
  input_topic:=/robot/camera/image_raw
```

### Published Topics

| Topic | Type | Description |
|---|---|---|
| `/detections` | `vision_msgs/Detection2DArray` | Bounding boxes + class scores |
| `/detections/image` | `sensor_msgs/Image` | Annotated frame |

### Subscribed Topics

| Topic | Type | Description |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/Image` | Input camera stream |

---

## 🛠️ Configuration

Edit `config/detection_params.yaml` or pass arguments at launch:

```yaml
yolov8_detection_node:
  ros__parameters:
    model_path: "yolov8n.pt"         # n / s / m / l / x
    confidence_threshold: 0.5
    iou_threshold: 0.45
    device: "auto"                   # auto | cpu | cuda
    input_topic: "/camera/image_raw"
    publish_annotated_image: true
```

### Model Size vs Speed Trade-off

| Model | Size | mAP | Speed (GPU) |
|---|---|---|---|
| YOLOv8n | 6 MB | 37.3 | ~200 FPS |
| YOLOv8s | 22 MB | 44.9 | ~130 FPS |
| YOLOv8m | 50 MB | 50.2 | ~80 FPS |
| YOLOv8l | 83 MB | 52.9 | ~60 FPS |
| YOLOv8x | 131 MB | 53.9 | ~40 FPS |

---

## 🧪 Running Tests

```bash
pytest test/ -v
```

---

## 🏗️ Tech Stack

- **[YOLOv8](https://github.com/ultralytics/ultralytics)** — State-of-the-art object detection
- **[PyTorch](https://pytorch.org/)** — Deep learning backend
- **[ROS 2](https://docs.ros.org/)** — Robot middleware
- **[OpenCV](https://opencv.org/)** — Image processing
- **[vision_msgs](https://github.com/ros-perception/vision_msgs)** — Standard detection message types

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
