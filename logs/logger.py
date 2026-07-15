import json
import os
from datetime import datetime, timezone

LOG_FILE_PATH = os.path.join(os.path.dirname(__file__), "resolution_log.json")


def log_resolution(customer_message: str, resolved_by: str, confidence_score: int) -> None:
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "customer_message": customer_message,
        "resolved_by": resolved_by,
        "confidence_score": confidence_score,
    }

    if os.path.exists(LOG_FILE_PATH):
        with open(LOG_FILE_PATH, "r") as f:
            records = json.load(f)
    else:
        records = []

    records.append(record)

    with open(LOG_FILE_PATH, "w") as f:
        json.dump(records, f, indent=2)


def get_resolution_stats() -> dict:
    if not os.path.exists(LOG_FILE_PATH):
        return {
            "total": 0,
            "tier_one": {"count": 0, "percentage": 0.0},
            "tier_two": {"count": 0, "percentage": 0.0},
        }

    with open(LOG_FILE_PATH, "r") as f:
        records = json.load(f)

    total = len(records)
    tier_one_count = sum(1 for r in records if r.get("resolved_by") == "tier_one")
    tier_two_count = sum(1 for r in records if r.get("resolved_by") == "tier_two")

    def pct(count: int) -> float:
        return round((count / total) * 100, 2) if total else 0.0

    return {
        "total": total,
        "tier_one": {"count": tier_one_count, "percentage": pct(tier_one_count)},
        "tier_two": {"count": tier_two_count, "percentage": pct(tier_two_count)},
    }
