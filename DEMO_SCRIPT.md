# Demo Video Script

## Suggested length: 3–4 minutes

### 1. Introduction (0:00–0:25)

**Show:** Project title slide or the Streamlit app landing view.

**Say:**

“Hello, this is my real-time people detection and counting project. It uses a custom-trained YOLOv8 model to detect visible people in webcam frames and show the current number of detections. This is a frame-by-frame count, not a count of unique visitors.”

### 2. Project and model (0:25–0:55)

**Show:** The project on GitHub and then the pink app.

**Say:**

“The model was trained using a Roboflow person-detection dataset in YOLO format. I trained and compared YOLOv8n and YOLOv8s. The app uses YOLOv8n, which achieved the better validation results in my runs.”

### 3. Live webcam demo (0:55–1:50)

**Show:** Click Start in the Streamlit webcam card. Move into and out of the frame; if possible, ask another person to join only with their permission.

**Say:**

“The pink boxes mark detected people. The number shows how many person detections are present in this frame, and the FPS indicator shows approximate processing speed. The count can change if someone is occluded or the model misses a detection.”

**Show:** Save a snapshot, then scroll to the gallery.

**Say:**

“I can save a snapshot of the annotated frame, which appears in the gallery below.”

### 4. Evaluation (1:50–2:40)

**Show:** The README or final report comparison table.

**Say:**

“I evaluated both models on 110 validation images containing 390 labeled people. YOLOv8n achieved precision 0.905, recall 0.838, mAP at 0.5 IoU of 0.912, and mAP at 0.5 to 0.95 of 0.641. Its validation inference time was about 3.8 milliseconds per image. YOLOv8s scored lower on these measurements in my run. These are validation results, not a separate test-set result, and validation speed is not the same as live webcam FPS.”

### 5. Design and implementation (2:40–3:10)

**Show:** App styling, project files, or GitHub README screenshot.

**Say:**

“The interface is built with Streamlit and custom CSS. I separated the theme and styling into their own files. Model weights, training runs, the Python environment, and dataset files are excluded from Git because they are large; setup instructions are in the README.”

### 6. Limitations and close (3:10–3:40)

**Show:** Final app screen.

**Say:**

“This prototype counts detections in each frame. It does not track individuals or count entries and exits. Performance can be affected by lighting, occlusion, camera angle, and dataset differences. Thank you for watching.”

## Recording checklist

- Close unrelated tabs and notifications; keep only the app and project materials visible.
- Use a quiet, well-lit environment and speak clearly.
- Start the Streamlit app before recording and confirm the webcam works.
- Allow camera use only for consenting participants.
- Avoid showing private files, API keys, or credentials.
- Keep the demo within the expected course duration.
- Record a short test first and check the audio and webcam feed.
- Export the final video in the format requested by the course.
