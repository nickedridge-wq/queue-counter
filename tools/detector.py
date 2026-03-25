from __future__ import annotations

import os
import logging

from PIL import Image
from inference_sdk import InferenceHTTPClient, InferenceConfiguration
from inference_sdk.http.errors import HTTPCallErrorError, HTTPClientError

from schemas.detection import BoundingBox, PersonDetection

logger = logging.getLogger(__name__)

_API_URL = "https://detect.roboflow.com"
_MODEL_ID = "coco/40"


def _get_client(confidence_threshold: float) -> InferenceHTTPClient:
    api_key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not api_key:
        raise RuntimeError("ROBOFLOW_API_KEY is not set")
    client = InferenceHTTPClient(api_url=_API_URL, api_key=api_key)
    client.configure(InferenceConfiguration(
        confidence_threshold=confidence_threshold,
        class_filter=["person"],
    ))
    return client


def detect_people(
    image: Image.Image,
    confidence_threshold: float = 0.45,
) -> list[PersonDetection]:
    if not isinstance(image, Image.Image):
        raise ValueError("image must be a PIL Image")

    client = _get_client(confidence_threshold)

    try:
        result = client.infer(image.convert("RGB"), model_id=_MODEL_ID)
    except (HTTPCallErrorError, HTTPClientError) as exc:
        logger.error("Roboflow inference failed: %s", exc)
        raise RuntimeError("People detection failed — check network and API key") from None

    detections: list[PersonDetection] = []
    for pred in result.get("predictions", []):
        # Client-side guards mirror the SDK configuration — ensures correct
        # behaviour even when the client is mocked in tests.
        if pred.get("class") != "person":
            continue
        if float(pred["confidence"]) < confidence_threshold:
            continue
        detections.append(
            PersonDetection(
                index=0,
                confidence=round(float(pred["confidence"]), 3),
                bbox=BoundingBox(
                    x=float(pred["x"]),
                    y=float(pred["y"]),
                    width=float(pred["width"]),
                    height=float(pred["height"]),
                ),
            )
        )

    detections.sort(key=lambda d: d.bbox.y)
    detections = [
        det.model_copy(update={"index": i})
        for i, det in enumerate(detections, start=1)
    ]
    return detections
