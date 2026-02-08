import numpy as np


class SimpleTracker:
    def __init__(self, max_disappeared=15, max_distance=80):
        self.next_id = 1
        self.objects = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, bbox):
        self.objects[self.next_id] = bbox
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def deregister(self, object_id):
        self.objects.pop(object_id, None)
        self.disappeared.pop(object_id, None)

    def update(self, bboxes):
        if len(bboxes) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return []

        input_centroids = np.zeros((len(bboxes), 2), dtype=int)
        for i, (x1, y1, x2, y2) in enumerate(bboxes):
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            input_centroids[i] = (cX, cY)

        if len(self.objects) == 0:
            for bbox in bboxes:
                self.register(bbox)
        else:
            object_ids = list(self.objects.keys())
            object_bboxes = list(self.objects.values())

            object_centroids = np.zeros((len(object_bboxes), 2), dtype=int)
            for i, (x1, y1, x2, y2) in enumerate(object_bboxes):
                object_centroids[i] = (int((x1 + x2) / 2.0), int((y1 + y2) / 2.0))

            D = np.linalg.norm(object_centroids[:, None] - input_centroids[None, :], axis=2)

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows = set()
            used_cols = set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols:
                    continue
                if D[row, col] > self.max_distance:
                    continue

                object_id = object_ids[row]
                self.objects[object_id] = bboxes[col]
                self.disappeared[object_id] = 0

                used_rows.add(row)
                used_cols.add(col)

            unused_rows = set(range(D.shape[0])).difference(used_rows)
            unused_cols = set(range(D.shape[1])).difference(used_cols)

            if D.shape[0] >= D.shape[1]:
                for row in unused_rows:
                    object_id = object_ids[row]
                    self.disappeared[object_id] += 1
                    if self.disappeared[object_id] > self.max_disappeared:
                        self.deregister(object_id)
            else:
                for col in unused_cols:
                    self.register(bboxes[col])

        return [{"id": object_id, "bbox": bbox} for object_id, bbox in self.objects.items()]
