"""Shared test helpers (importable as a regular module, unlike conftest.py)."""
from schemas.detection import BoundingBox, PersonDetection


def make_detections(
    n: int,
    *,
    x_start: float = 50,
    x_step: float = 0,
    y_start: float = 0,
    y_step: float = 30,
    width: float = 50,
    height: float = 100,
) -> list[PersonDetection]:
    return [
        PersonDetection(
            index=i + 1,
            confidence=0.9,
            bbox=BoundingBox(
                x=x_start + i * x_step,
                y=y_start + i * y_step,
                width=width,
                height=height,
            ),
        )
        for i in range(n)
    ]
