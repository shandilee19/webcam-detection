# Real-Time People Detection and Counting with a Webcam

## Abstract

This project implements a local, real-time people-detection demo using a webcam. A custom YOLOv8 object detector identifies visible people in each video frame, and the application reports the number of detections in that frame. Two model sizes, YOLOv8n and YOLOv8s, were trained and compared on the same validation split. In the recorded validation run, YOLOv8n achieved higher precision, recall, and mAP while also having lower per-image inference time. A Streamlit application presents the live detector in a custom baby-pink interface.

The count is a frame-by-frame estimate: it is not a count of unique visitors over time.

## 1. Introduction

People counting is useful in settings such as occupancy monitoring and crowd-flow analysis. This project explores a basic computer-vision approach: detect people in each webcam frame and count the detections. The implementation is intended as a local engineering demo and does not identify individuals.

### Objectives

- Train a custom object detector for the `Person` class.
- Run webcam inference locally on an Apple Silicon Mac using PyTorch MPS.
- Display bounding boxes, current-frame count, and FPS.
- Build a Streamlit interface with a soft pink theme and snapshot gallery.
- Compare YOLOv8n and YOLOv8s using validation metrics and inference timing.

## 2. Dataset

The dataset was obtained from Roboflow Universe as a YOLO-format object-detection dataset. The dataset project lists an MIT license: [Roboflow dataset project](https://app.roboflow.com/shandilee/person-hgivm-w2umo/1). The downloaded version used one class, `Person`.

| Split | Images | Person instances |
|---|---:|---:|
| Training | 458 | Not recorded |
| Validation | 110 | 390 |
| Test | Not available | Not available |

The data configuration is `data/person/data.yaml`. The dataset is kept outside Git because of its size. Review the original dataset page and its license conditions before redistributing any dataset content.

## 3. Method

### Model and training

Ultralytics YOLOv8 was used with pretrained weights as the starting point. The project trained a nano model (YOLOv8n) as the baseline and a small model (YOLOv8s) for comparison. Training was configured for 50 epochs, image size 640, batch size 8, patience 10, and zero data-loader workers, using the MPS device.

| Model | Training weights output |
|---|---|
| YOLOv8n | `runs/train/yolov8n_person/weights/best.pt` |
| YOLOv8s | `runs/train/yolov8s_person/weights/best.pt` |

Training stopped according to the Ultralytics training run; the exact completed epoch and training duration were not recorded for this report.

### Live inference and counting

The webcam frame is passed to the selected trained detector. The predicted person boxes are drawn on the frame. The count shown is the number of person boxes returned for that frame. FPS is computed from the elapsed time between processed frames.

The Streamlit app uses the YOLOv8n model, displays live video and statistics, and can save snapshots to `assets/snapshots/`. The webcam can be started and stopped in the browser.

## 4. Evaluation

Both models were evaluated on the same 110-image validation split, containing 390 labeled people. Results below are from the recorded Ultralytics validation runs.

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Inference time |
|---|---:|---:|---:|---:|---:|
| YOLOv8n | 0.905 | 0.838 | 0.912 | 0.641 | 3.8 ms/image |
| YOLOv8s | 0.792 | 0.811 | 0.871 | 0.558 | 6.9 ms/image |

The YOLOv8n run performed better on all four reported validation metrics and had lower measured validation inference time. The reported times are per-image validation measurements, not a controlled live-webcam FPS benchmark. The live FPS depends on the webcam, computer load, and inference pipeline.

Confusion-matrix plots were generated locally:

- YOLOv8n: `runs/detect/val/confusion_matrix.png`
- YOLOv8s: `runs/detect/val-2/confusion_matrix.png`

These output folders are excluded from Git, so the plots are not included in the repository.

## 5. Application

The project includes:

- `detect.py` for the initial pretrained webcam check.
- `train.py` for YOLOv8n baseline and YOLOv8s comparison training.
- `live.py` for custom-model webcam detection and frame-by-frame counting.
- `app.py` for the Streamlit application.
- `.streamlit/config.toml` and `assets/style.css` for the pink theme and UI styling.

The app screenshot is available at [assets/app-screenshot.png](assets/app-screenshot.png).

## 6. Limitations

- The dataset has 568 images across training and validation and no test split, so the reported results are validation results rather than an independent final test.
- The counter reports detections in the current frame. It does not track identities, deduplicate people across frames, or count entries and exits.
- Occlusion, unusual camera angles, lighting, image quality, and crowded scenes can affect detections.
- Validation inference time and live webcam FPS measure different conditions and should not be directly treated as equivalent.
- Results from this dataset may not generalize to locations or camera setups that differ from its images.

## 7. Privacy and responsible use

The demo counts visible person detections and does not intentionally identify individuals. Webcam use should be disclosed to people being recorded, and camera permission should be obtained where required. Saved snapshots may contain identifiable people; store them securely and delete them when no longer needed. Do not use the frame count as a definitive occupancy or safety measurement without further validation.

## 8. Conclusion and future work

The project demonstrates a complete local path from a custom YOLO dataset to webcam inference and a Streamlit interface. In the measured validation run, YOLOv8n was the best choice of the two models tested, balancing higher accuracy metrics with lower per-image validation inference time.

Future work could collect a larger and more representative dataset, create a separate test split, measure live FPS under repeatable conditions, and add object tracking if unique-person or entry/exit counts are required.

## References

1. Ultralytics, YOLO documentation: https://docs.ultralytics.com/
2. Roboflow Universe dataset: https://app.roboflow.com/shandilee/person-hgivm-w2umo/1

