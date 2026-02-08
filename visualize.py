import cv2


def draw_bbox(frame, bbox, color=(0, 255, 0), label=None):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    if label:
        cv2.putText(frame, label, (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def draw_skeleton(frame, keypoints):
    if not keypoints:
        return

    def draw_point(p):
        if p is None:
            return
        cv2.circle(frame, p, 4, (255, 255, 0), -1)

    for p in keypoints.values():
        draw_point(p)


def draw_status(frame, bbox, status):
    x1, y1, x2, y2 = bbox
    cv2.putText(frame, status, (x1, y2 + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
