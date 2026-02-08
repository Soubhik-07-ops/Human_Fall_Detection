from ultralytics import YOLO


class YoloPersonDetector:
    def __init__(self, model_path="yolov8n.pt", conf=0.3, iou=0.5, device=None):
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.device = device

    def track(self, frame):
        results = self.model.track(
            frame,
            conf=self.conf,
            iou=self.iou,
            classes=[0],
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False,
            device=self.device
        )

        tracks = []
        if not results:
            return tracks

        r = results[0]
        if r.boxes is None:
            return tracks

        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()

        ids = None
        if r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)

        for i, ((x1, y1, x2, y2), c) in enumerate(zip(boxes, confs)):
            track_id = int(ids[i]) if ids is not None else i
            tracks.append({
                "id": track_id,
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "conf": float(c)
            })

        return tracks
