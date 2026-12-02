# People Count Studio

A real-time people-detection and counting demo built with YOLOv8, OpenCV, PyTorch MPS, and Streamlit. The interface uses a soft pink theme.

The detector counts visible person detections in each video frame. It is a frame-by-frame estimate, not a unique-visitor counter.

## Demo

![People Count Studio screenshot](assets/app-screenshot.png)

## Features

- Custom-trained YOLOv8 person detector
- Live webcam inference with person boxes, current-frame count, and FPS
- Optional saved snapshots and a masonry-style gallery
- Streamlit interface styled with separate CSS and theme configuration
- Runs locally on Apple Silicon using PyTorch MPS

## Requirements

- macOS on Apple Silicon (MPS-capable) for GPU inference
- Python 3.10–3.12
- Webcam access permission for the terminal/browser

## Setup

```bash
python3.12 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The custom YOLOv8n weights used by the app are included at `models/person_yolov8n.pt`. The Roboflow YOLO-format dataset remains excluded from Git; place it at `data/person/` if you want to train or evaluate locally.

```text
models/person_yolov8n.pt
```

Check `data/person/data.yaml` and its train/validation paths before training.

## Run the app

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, start the webcam in the app, and allow camera access when prompted.

## Deploy on Streamlit Community Cloud

The app's custom YOLOv8n weights are included at `models/person_yolov8n.pt` so the hosted app can load them. Dataset files, training outputs, and other model weights remain excluded from Git.

On Apple Silicon, the app uses MPS. On a hosted Linux server without MPS, it automatically uses CPU, so live inference may be slower. The app uses WebRTC with a public STUN server to connect to the browser camera.

`packages.txt` installs the Linux runtime libraries needed by OpenCV on Streamlit Community Cloud. The standard `opencv-python` package is used so the local OpenCV webcam scripts retain GUI support.

**Privacy:** In the hosted version, webcam frames are transmitted from the browser to the Streamlit server for inference. The app does not request audio. Use the hosted live demo only with informed consent; use the local app for private footage. Streamlit Community Cloud's local filesystem is temporary, so snapshots may not persist after a restart.

To deploy, create or sign in to a Streamlit Community Cloud account, choose this GitHub repository and the `main` branch, set `app.py` as the entry point, and deploy. Keep the repository public or configure access as appropriate for the hosting plan.

For the OpenCV webcam demo:

```bash
python live.py
```

Press `Q` in the OpenCV window to quit.

## Train and evaluate

Train the YOLOv8n baseline:

```bash
python train.py
```

Train the YOLOv8s comparison model:

```bash
python train.py --model yolov8s.pt
```

The training script uses the Apple MPS device. Model weights are downloaded by Ultralytics when they are not already available locally.

Evaluate the baseline:

```bash
yolo val model=runs/train/yolov8n_person/weights/best.pt data=data/person/data.yaml device=mps plots=True
```

Evaluate YOLOv8s by replacing `yolov8n_person` with `yolov8s_person`.

## Validation results

Results from this project's validation run on 110 images and 390 labeled people:

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference time |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 0.905 | 0.838 | 0.912 | 0.641 | 3.8 ms/image |
| YOLOv8s | 0.792 | 0.811 | 0.871 | 0.558 | 6.9 ms/image |

These are validation-set measurements, not guaranteed performance on other cameras or scenes. The inference times are per-image validation measurements, not live webcam FPS.

## Dataset attribution

The Person dataset was obtained from Roboflow Universe and is listed as MIT licensed:
[Person dataset project](https://app.roboflow.com/shandilee/person-hgivm-w2umo/1).
Review the original dataset page and license terms before redistribution. The dataset files are intentionally not included in this repository.

## Project layout

```text
.
├── .streamlit/config.toml
├── app.py
├── assets/style.css
├── detect.py
├── live.py
├── train.py
├── requirements.txt
├── data/                 # local dataset, ignored by Git
└── runs/                 # local training outputs and weights, ignored by Git
```
