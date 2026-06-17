# Smart Waste Management System

A video-based smart waste management and overflow detection system. It utilizes YOLOv8 models to monitor dustbins, track fill levels, and trigger alerts when bins are overflowing.

## Features

- **Bin Detection**: Utilizes YOLOv8 models (YOLO-World for zero-shot detection or YOLOv8-OpenImagesV7) to detect waste bins in video feeds.
- **Overflow Detection**: Estimates the fill-level of the bin based on image processing, bounding boxes, and object detection.
- **Configurable Thresholds**: Trigger alerts when bins reach a certain fill percentage (default: 65%).
- **Dashboard & Monitoring**: Real-time visualization using Streamlit and OpenCV.
- **Robust Tracking**: Handles multiple cameras, with built-in scene stability, camera drift guards, and bounding box smoothing.

## Requirements

- Python 3.8+
- OpenCV (`opencv-python`)
- Ultralytics (`ultralytics`)
- Streamlit
- Numpy
- Pillow

## Installation

1. Create and activate a Python virtual environment:
   ```bash
   python -m venv .venv
   
   # Windows
   .\.venv\Scripts\Activate.ps1
   
   # macOS/Linux
   source .venv/bin/activate
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. **Note:** YOLO model weights (`yolov8s-world.pt`, `yolov8l-oiv7.pt`, etc.) will automatically be downloaded by Ultralytics the first time you run the application.

## Usage

You can run the main system using the CLI interface:

```bash
# Run with default settings (configured in config.py)
python main.py

# Run on a specific video file or camera index
python main.py --source assets/v1.mp4

# Run with a custom fill threshold (e.g., 70%)
python main.py --threshold 70

# Show live annotated video window
python main.py --show
```

### Benchmarking

You can compare the detection performance between YOLO-World and Open Images V7 models using the included benchmark script:

```bash
# Run benchmark on all videos in assets/ directory
python benchmark.py

# Run on specific videos and sample every 2nd frame
python benchmark.py --stride 2 --videos assets/v1.mp4 assets/v2.mp4
```

## Configuration

The system is highly configurable. Open `config.py` to tune:
- Video sources (`VIDEO_SOURCES`)
- YOLO Backend (`world` or `oiv7`)
- Confidence thresholds (`WORLD_CONFIDENCE`, `OIV7_CONFIDENCE`, etc.)
- Overflow zones, diff thresholds, and rim tracking limits
- Camera movement and scene drift guard settings
- Alert cool-down periods (`ALERT_COOLDOWN_SECONDS`)

## Architecture Overview

- `main.py`: CLI entry point to start the video processing pipeline.
- `config.py`: Global configuration and tuning parameters.
- `benchmark.py`: Performance and detection comparison script.
- `detector/`: Contains logic for YOLO object detection, temporal hysteresis, and video frame processing.
- `alerts/`: Handles overflow alert logic and cooldowns.
- `dashboard/`: Streamlit dashboard components for live monitoring.
- `utils/`: Common utilities including custom logging.
