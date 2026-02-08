from datetime import datetime, timezone


def create_event(camera_id, person_id, confidence):
    return {
        "event_type": "fall_detected",
        "camera_id": camera_id,
        "person_id": str(person_id),
        "confidence": round(float(confidence), 3),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
