import time

import cv2
import torch
from ultralytics import YOLO


def main():
    # Use Apple's GPU (MPS); fall back to CPU if MPS is unavailable.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # Downloads the pretrained YOLOv8n weights the first time you run this.
    model = YOLO("yolov8n.pt")

    # Open the Mac's default webcam.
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

            # Run YOLO detection on this frame using MPS or CPU.
            results = model.predict(frame, device=device, verbose=False)
            annotated_frame = results[0].plot()

            # Show approximate frames per second (FPS).
            current_time = time.time()
            fps = 1 / max(current_time - previous_time, 1e-6)
            previous_time = current_time
            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f} | Device: {device}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

            cv2.imshow("YOLOv8n Webcam Test - press Q to quit", annotated_frame)

            # Press Q in the video window to stop the demo.
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()