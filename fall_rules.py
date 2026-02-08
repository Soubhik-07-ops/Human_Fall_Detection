class PersonState:
    def __init__(self):
        self.state = "NORMAL"
        self.candidate_hits = 0
        self.fall_hits = 0
        self.last_event_time = 0.0
        self.prev_h = None


class FallDetector:
    def __init__(self, cooldown=6.0):
        self.states = {}
        self.cooldown = cooldown

        # thresholds
        self.candidate_frames = 3
        self.confirm_frames = 5

        self.angle_thresh = 70
        self.head_low_thresh = 0.55

        self.aspect_candidate_thresh = 1.2
        self.aspect_confirm_thresh = 0.9

        # bbox shrink fall confirmation
        self.bbox_shrink_ratio = 0.75  # height drops to 75% suddenly

    def _get(self, pid):
        if pid not in self.states:
            self.states[pid] = PersonState()
        return self.states[pid]

    def prune_missing(self, active_ids):
        for pid in list(self.states.keys()):
            if pid not in active_ids:
                self.states.pop(pid, None)

    def update(self, pid, feat, t):
        st = self._get(pid)

        # cooldown
        if st.last_event_time and (t - st.last_event_time) < self.cooldown:
            return "FALL DETECTED", False, 1.0

        angle = feat.get("orientation_angle")
        head = feat.get("head_rel_y")
        aspect = feat.get("bbox_aspect_ratio")
        bh = feat.get("bbox_h")

        # --- Candidate rule ---
        pose_candidate = False
        if angle is not None and angle > self.angle_thresh:
            pose_candidate = True
        if head is not None and head > self.head_low_thresh:
            pose_candidate = True

        bbox_candidate = aspect is not None and aspect < self.aspect_candidate_thresh

        candidate = pose_candidate or bbox_candidate

        if candidate:
            st.candidate_hits += 1
        else:
            st.candidate_hits = max(0, st.candidate_hits - 1)
            st.fall_hits = max(0, st.fall_hits - 1)

        if st.candidate_hits < self.candidate_frames:
            st.prev_h = bh
            return "NORMAL", False, 0.0

        # --- Confirm fall rule ---
        horizontal_confirm = aspect is not None and aspect < self.aspect_confirm_thresh
        strong_pose_confirm = (angle is not None and angle > 80) or (head is not None and head > 0.65)

        # bbox shrink
        shrink_confirm = False
        if st.prev_h is not None and bh is not None and st.prev_h > 0:
            if bh < st.prev_h * self.bbox_shrink_ratio:
                shrink_confirm = True

        confirm = horizontal_confirm and (strong_pose_confirm or shrink_confirm)

        if confirm:
            st.fall_hits += 1
        else:
            st.fall_hits = max(0, st.fall_hits - 1)

        st.prev_h = bh

        if st.fall_hits >= self.confirm_frames:
            st.last_event_time = t
            return "FALL DETECTED", True, 0.95

        return "CANDIDATE", False, 0.75
