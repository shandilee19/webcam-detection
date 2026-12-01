import argparse
from pathlib import Path

import torch
from ultralytics import YOLO


# Find the project folder from this script so it works from any terminal location.
PROJECT_DIR = Path(__file__).resolve().parent
DATA_YAML = PROJECT_DIR / "data" / "person" / "data.yaml"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a YOLOv8 person detector.")
    parser.add_argument(
        "--model",
        choices=("yolov8n.pt", "yolov8s.pt"),
        default="yolov8n.pt",
        help="YOLOv8 model size to train (default: yolov8n.pt).",
    )
    args = parser.parse_args()

    # This project uses Apple's GPU through MPS, never CUDA.
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "PyTorch MPS is unavailable. Activate the project's Python 3.12 "
            "venv and verify torch.backends.mps.is_available() is True."
        )

    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}")

    # YOLOv8n is the baseline; YOLOv8s is the improved accuracy comparison.
    model = YOLO(args.model)
    run_name = f"{Path(args.model).stem}_person"

    # Train using the dataset's existing train/validation split.
    model.train(
        data=str(DATA_YAML),
        epochs=50,
        imgsz=640,
        batch=8,
        device="mps",
        workers=0,
        patience=10,
        project=str(PROJECT_DIR / "runs" / "train"),
        name=run_name,
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
