from datetime import datetime

from pydantic import BaseModel


class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float


class PersonDetection(BaseModel):
    index: int
    confidence: float
    bbox: BoundingBox


class QueueAnalysis(BaseModel):
    count: int
    detections: list[PersonDetection]
    wait_minutes: float
    recommendation: str
    scenario: str
    avg_service_seconds: int


class CapacityStatus(BaseModel):
    max_capacity: int
    utilisation_pct: float   # 0–100
    tier: str                # "OK" | "WARNING" | "CRITICAL"


class SessionEntry(BaseModel):
    timestamp: datetime
    count: int
    wait_minutes: float
    scenario: str
    capacity_pct: float | None
