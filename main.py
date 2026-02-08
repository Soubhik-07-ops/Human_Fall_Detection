import cv2
import argparse
import json
import os
from datetime import datetime, timezone
from collections import defaultdict, deque

from yolo_person import YoloPersonDetector
from mediapipe_pose import MediaPipePoseEstimator
from tracker import SimpleTracker


# -------------------------
# Production fall parameters
# -------------------------
CANDIDATE_MIN_TIME = 0.7
POST_FALL_STILL_TIME = 1.0
FALL_EVENT_COOLDOWN = 4.0

ASPECT_FALL_THRESH = 0.85
ANGLE_FALL_THRESH = 70
HEAD_LOW_THRESH = 0.33

SUDDEN_DROP_THRESH = 0.12
MIN_BBOX_HEIGHT = 120


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_fall_event(event, out_dir="events"):
    ensure_dir(out_dir)
    with open(os.path.join(out_dir, "fall_events.jsonl"), "a") as f:
        f.write(json.dumps(event) + "\n")


def calc_aspect_ratio(bbox):
    x1, y1, x2, y2 = bbox
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    return w / h


def bbox_center_y(bbox):
    x1, y1, x2, y2 = bbox
    return (y1 + y2) / 2.0


def rel_drop(prev_cy, curr_cy, bbox_h):
    if bbox_h <= 1:
        return 0.0
    return (curr_cy - prev_cy) / bbox_h


def draw_box(frame, bbox, color, label):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame, label, (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="0")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    if args.source != "0" and not os.path.exists(args.source):
        candidate = os.path.join("Videos", args.source)
        if os.path.exists(candidate):
            args.source = candidate

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("❌ Cannot open:", source)
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 1:
        fps = 25.0

    print(f"✅ Source: {source}")
    print(f"✅ FPS   : {fps}")

    detector = YoloPersonDetector("yolov8n.pt", conf=0.35, iou=0.5, device=args.device)
    pose = MediaPipePoseEstimator()

    # ✅ FIXED tracker constructor
    tracker = SimpleTracker(max_disappeared=20, max_distance=80)

    state = defaultdict(lambda: {
        "status": "NORMAL",
        "candidate_since": None,
        "post_fall_since": None,
        "last_event_time": -9999.0,
        "prev_cy": None,
    })

    frame_index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_index += 1
        t = frame_index / fps

        # ✅ YOLO tracking
        tracks = detector.track(frame)

        for tr in tracks:
            pid = tr["id"]
            bbox = tr["bbox"]

            x1, y1, x2, y2 = bbox
            bbox_h = max(1, y2 - y1)

            if bbox_h < MIN_BBOX_HEIGHT:
                continue

            cy = bbox_center_y(bbox)
            aspect = calc_aspect_ratio(bbox)

            pose_res = pose.estimate(frame, bbox)
            angle = pose_res.get("angle")
            head_rel_y = pose_res.get("head_rel_y")

            posture_like_fall = False
            if aspect >= ASPECT_FALL_THRESH:
                posture_like_fall = True
            if angle is not None and angle >= ANGLE_FALL_THRESH:
                posture_like_fall = True
            if head_rel_y is not None and head_rel_y >= HEAD_LOW_THRESH:
                posture_like_fall = True

            prev_cy = state[pid]["prev_cy"]
            drop = rel_drop(prev_cy, cy, bbox_h) if prev_cy else 0.0
            state[pid]["prev_cy"] = cy

            cooldown_ok = (t - state[pid]["last_event_time"]) > FALL_EVENT_COOLDOWN
            st = state[pid]["status"]

            # ---------------- STATE MACHINE ----------------

            if st == "NORMAL":
                if posture_like_fall and cooldown_ok:
                    state[pid]["status"] = "CANDIDATE"
                    state[pid]["candidate_since"] = t

            elif st == "CANDIDATE":
                if posture_like_fall:
                    cand_time = t - state[pid]["candidate_since"]
                    sudden = drop > SUDDEN_DROP_THRESH
                    strong = (aspect > 1.05) or (angle and angle > 85)

                    if cand_time >= CANDIDATE_MIN_TIME and (sudden or strong):
                        state[pid]["status"] = "POST_FALL"
                        state[pid]["post_fall_since"] = t
                else:
                    state[pid]["status"] = "NORMAL"

            elif st == "POST_FALL":
                still_fall = posture_like_fall and aspect >= ASPECT_FALL_THRESH

                if still_fall:
                    post_time = t - state[pid]["post_fall_since"]

                    if post_time >= POST_FALL_STILL_TIME and cooldown_ok:
                        state[pid]["status"] = "FALL"
                        state[pid]["last_event_time"] = t

                        event = {
                            "event_type": "fall_detected",
                            "camera_id": "CAM_01",
                            "person_id": str(pid),
                            "confidence": round(min(0.99, 0.7 + post_time), 3),
                            "video_time_sec": round(t, 3),
                            "timestamp": utc_now(),
                        }

                        print("✅ FALL EVENT:", event)
                        save_fall_event(event)
                else:
                    state[pid]["status"] = "NORMAL"

            elif st == "FALL":
                if not posture_like_fall and (t - state[pid]["last_event_time"]) > 1.5:
                    state[pid]["status"] = "NORMAL"

            # ---------------- DRAW ----------------

            st = state[pid]["status"]
            color = (0, 255, 0) if st == "NORMAL" else \
                    (0, 255, 255) if st == "CANDIDATE" else \
                    (0, 165, 255) if st == "POST_FALL" else \
                    (0, 0, 255)

            draw_box(frame, bbox, color, f"ID={pid} {st}")

            if args.debug:
                print(f"[DEBUG] t={t:.2f} ID={pid} status={st} "
                      f"angle={angle} head={head_rel_y} aspect={aspect:.2f} drop={drop:.3f}")

        if args.show:
            cv2.imshow("Fall Detection", frame)
            if cv2.waitKey(1) & 0xFF in (27, ord('q')):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("✅ Done")


if __name__ == "__main__":
    main()
