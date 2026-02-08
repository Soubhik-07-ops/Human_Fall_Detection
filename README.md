# Real-Time Fall Detection System using YOLOv8 + MediaPipe Pose

## Project Overview
This project implements a real-time fall detection pipeline that combines robust person detection and tracking (YOLOv8 + ByteTrack) with human pose estimation (MediaPipe Pose). It is designed for CCTV and assisted-living environments where fast, reliable detection and clear event logging are required. The system processes live webcam feeds or recorded videos and writes confirmed fall events to a structured JSONL log for downstream alerting or audit.

## Problem Statement
Falls are a major safety risk for elderly and vulnerable populations. In typical CCTV deployments, monitoring staff may miss critical events due to workload or camera coverage. An automated fall detection system can provide timely alerts, reduce response time, and support scalable monitoring across multiple cameras.

## Objectives of the Project
- Detect persons in real time in CCTV or webcam feeds.
- Track individuals across frames and maintain consistent IDs.
- Estimate body posture and orientation to identify fall-like behavior.
- Apply a robust state machine with temporal thresholds to reduce false positives.
- Log confirmed fall events in a machine-readable format for integration.

## System Architecture
1. **Video Input**: Webcam or video file is opened via OpenCV.
2. **Person Detection + Tracking**: YOLOv8 detects persons and ByteTrack assigns track IDs.
3. **Pose Estimation**: MediaPipe Pose runs on each person ROI to extract keypoints.
4. **Feature Extraction**: Compute aspect ratio, head position, orientation proxies, and motion drop.
5. **Fall State Machine**: Use temporal logic to progress through candidate and post-fall states.
6. **Event Logging**: Confirmed falls are stored in `events/fall_events.jsonl`.
7. **Visualization (optional)**: Color-coded bounding boxes display state transitions.

## Technologies Used
- **Python**
- **YOLOv8 (Ultralytics)**
- **MediaPipe Pose**
- **OpenCV**
- **NumPy**

## Folder Structure
```
Fall_and_Human_Posture_Detection_Model/
├─ main.py                  # Main pipeline: detection, pose, state machine, logging
├─ yolo_person.py           # YOLOv8 person detection + ByteTrack tracking wrapper
├─ mediapipe_pose.py        # MediaPipe Pose estimator for keypoints
├─ tracker.py               # Centroid-based tracker (optional/alternative)
├─ fall_rules.py            # Alternative rule-based fall logic (not used in main.py)
├─ event_emitter.py         # Utility to format fall event JSON
├─ visualize.py             # Drawing utilities for bbox/skeleton/status
├─ requirements.txt         # Python dependencies
├─ yolov8n.pt               # YOLOv8 nano model weights
├─ events/
│  └─ fall_events.jsonl     # Output log of fall events (JSON Lines)
└─ Videos/                  # Place input videos here (optional)
```

## How the System Works (Step-by-Step Pipeline)
1. **Person detection**  
   YOLOv8 detects all persons in each frame and assigns track IDs using ByteTrack.
2. **Tracking**  
   Track IDs remain stable across frames to maintain a consistent person identity.
3. **Pose estimation**  
   MediaPipe Pose estimates keypoints inside each person bounding box.
4. **Fall detection logic**  
   A state machine uses posture cues, aspect ratio, head position, and sudden drop.
5. **Event logging**  
   When a fall is confirmed, a JSON event is appended to `events/fall_events.jsonl`.

## Fall Detection Logic Explanation
The system uses a 4-state machine per person: `NORMAL → CANDIDATE → POST_FALL → FALL`.

- **Candidate state**  
  Triggered when posture looks fall-like:
  - Aspect ratio (width/height) >= `0.85`  
  - OR body angle >= `70°`  
  - OR head position is low (`head_rel_y >= 0.33`)

- **Post-Fall state**  
  Entered if the candidate persists for at least `0.7s` **and**:
  - A sudden vertical drop occurs (`drop > 0.12`), **or**
  - Strong posture evidence exists (aspect > `1.05` or angle > `85°`)

- **Confirmed Fall**  
  If the person remains in a fall-like posture for `>= 1.0s`, a fall is confirmed.
  A cooldown of `4.0s` prevents duplicate events for the same person.

- **Key Thresholds Used**
  - `CANDIDATE_MIN_TIME = 0.7s`
  - `POST_FALL_STILL_TIME = 1.0s`
  - `FALL_EVENT_COOLDOWN = 4.0s`
  - `ASPECT_FALL_THRESH = 0.85`
  - `ANGLE_FALL_THRESH = 70°`
  - `HEAD_LOW_THRESH = 0.33`
  - `SUDDEN_DROP_THRESH = 0.12`
  - `MIN_BBOX_HEIGHT = 120 px`

## Installation Guide
1. **Create and activate a virtual environment**
```bash
python -m venv .venv
.\.venv\Scripts\activate
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Fix NumPy / MediaPipe issues (if any)**
If you see import or ABI errors with MediaPipe, pin NumPy below 2.x:
```bash
pip install "numpy<2.0"
```

## How to Run the Project
### Webcam
```bash
python main.py --source 0 --show
```

### Video file
Place videos inside `Videos/` or pass a direct path:
```bash
python main.py --source Videos/sample.mp4 --show
```

Optional flags:
- `--debug` prints per-frame diagnostic details.
- `--device` selects inference device (e.g., `cpu`, `cuda:0`).

## Output Explanation
- **Bounding box colors**
  - `Green`: NORMAL
  - `Yellow`: CANDIDATE
  - `Orange`: POST_FALL
  - `Red`: FALL (confirmed)

- **Event JSON file**
  Confirmed events are appended to `events/fall_events.jsonl` in JSON Lines format.

Example event:
```json
{
  "event_type": "fall_detected",
  "camera_id": "CAM_01",
  "person_id": "4",
  "confidence": 0.99,
  "video_time_sec": 7.958,
  "timestamp": "2026-02-07T15:56:25.784195+00:00"
}
```

## Performance Notes
- **Real-time capability**: YOLOv8n is optimized for speed and can run in real time on most GPUs and many modern CPUs.
- **Limitations**:
  - Occlusions or crowded scenes can reduce tracking accuracy.
  - Low-light or low-resolution footage reduces pose quality.
  - Unusual postures (sitting/lying quickly) may trigger false positives.
  - Single-camera 2D cues cannot fully disambiguate all fall scenarios.

## Future Improvements
- Add a deep learning fall classifier trained on fall datasets.
- Extend to multi-camera fusion with consistent global IDs.
- Push alerts to a cloud service or mobile app in real time.

## Conclusion
This system provides a practical, real-time fall detection pipeline by integrating YOLOv8 and MediaPipe Pose with a robust state machine. It offers clear event logging and is suitable for CCTV monitoring and assisted-living deployments, while leaving room for advanced AI upgrades.

## Author / Student
**Name:** Soubhik Roy 
**Department:** Computer Science and Engineering  
**Institution:** VIT BHOPAL UNIVERSITY