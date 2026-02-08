import cv2
import mediapipe as mp


class MediaPipePoseEstimator:
    def __init__(
        self,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        visibility_threshold=0.5,
    ):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.visibility_threshold = visibility_threshold

        self.landmark_map = {
            "nose": self.mp_pose.PoseLandmark.NOSE,
            "left_shoulder": self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            "right_shoulder": self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            "left_hip": self.mp_pose.PoseLandmark.LEFT_HIP,
            "right_hip": self.mp_pose.PoseLandmark.RIGHT_HIP,
        }

    def estimate(self, frame, bbox):
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]

        x1 = max(0, min(x1, w - 1))
        x2 = max(0, min(x2, w - 1))
        y1 = max(0, min(y1, h - 1))
        y2 = max(0, min(y2, h - 1))

        if x2 <= x1 or y2 <= y1:
            return {}

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return {}

        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            return {}

        crop_h, crop_w = crop.shape[:2]
        keypoints = {}

        for name, lm_enum in self.landmark_map.items():
            lm = result.pose_landmarks.landmark[lm_enum.value]

            if lm.visibility < self.visibility_threshold:
                keypoints[name] = None
                continue

            px = int(lm.x * crop_w) + x1
            py = int(lm.y * crop_h) + y1
            keypoints[name] = (px, py)

        return keypoints
