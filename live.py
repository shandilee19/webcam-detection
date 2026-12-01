import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = PROJECT_DIR / "runs" / "train" / "yolov8n_person" / "weights" / "best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run person detection on a webcam.")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to trained YOLO weights (default: best YOLOv8n person model).",
    )
    args = parser.parse_args()

    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "PyTorch MPS is unavailable. Activate the project's Python 3.12 "
            "venv and verify torch.backends.mps.is_available() is True."
        )
    if not args.model.is_file():
        raise FileNotFoundError(f"Trained model not found: {args.model}")

    model = YOLO(str(args.model))
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Could not open the webcam. Check macOS camera permission "
            "for VS Code (System Settings > Privacy & Security > Camera)."
        )

    previous_time = time.time()
    try:
        while True:
            success, frame = camera.read()
            if not success:
                raise RuntimeError("Could not read a frame from the webcam.")

            results = model.predict(frame, device="mps", verbose=False)
            annotated_frame = results[0].plot()
            people_count = len(results[0].boxes)

            current_time = time.time()
            fps = 1 / max(current_time - previous_time, 1e-6)
            previous_time = current_time

            cv2.putText(
                annotated_frame,
                f"People: {people_count} | FPS: {fps:.1f} | Device: MPS",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Custom People Detection - press Q to quit", annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
