from schemas.detection import CapacityStatus, PersonDetection, QueueAnalysis

SCENARIO_PRESETS: dict[str, int] = {
    "Supermarket checkout": 180,
    "Coffee shop": 90,
    "Fast food": 60,
    "DMV / Government": 300,
    "Custom": 120,
}


def analyze_queue(
    detections: list[PersonDetection],
    scenario: str = "Coffee shop",
    custom_service_seconds: int | None = None,
) -> QueueAnalysis:
    if scenario == "Custom" and custom_service_seconds is not None:
        if custom_service_seconds <= 0:
            raise ValueError("custom_service_seconds must be a positive integer")
        avg_seconds = custom_service_seconds
    else:
        avg_seconds = SCENARIO_PRESETS.get(scenario, 90)

    count = len(detections)
    wait_minutes = (count * avg_seconds) / 60.0

    if wait_minutes < 5:
        recommendation = "✅ Short wait — queue is moving quickly"
    elif wait_minutes <= 15:
        recommendation = "⚠️ Moderate wait — consider another time"
    else:
        recommendation = "❌ Long wait — expect a significant delay"

    return QueueAnalysis(
        count=count,
        detections=detections,
        wait_minutes=round(wait_minutes, 1),
        recommendation=recommendation,
        scenario=scenario,
        avg_service_seconds=avg_seconds,
    )


def compute_capacity_status(count: int, max_capacity: int) -> CapacityStatus:
    pct = (count / max_capacity) * 100 if max_capacity > 0 else 0.0
    if pct >= 90:
        tier = "CRITICAL"
    elif pct >= 70:
        tier = "WARNING"
    else:
        tier = "OK"
    return CapacityStatus(max_capacity=max_capacity, utilisation_pct=round(pct, 1), tier=tier)
