from __future__ import annotations

import os
import base64
import io
import logging

import requests
from PIL import Image

from schemas.detection import BoundingBox, PersonDetection

logger = logging.getLogger(__name__)

_API_URL = "https://detect.roboflow.com"
_MODEL_ID = "coco/3"
MAX_DIM = 1280
_REQUEST_TIMEOUT = 30  # seconds


def _get_api_key() -> str:
    key = os.environ.get("ROBOFLOW_API_KEY", "")
    if not key:
        raise RuntimeError("ROBOFLOW_API_KEY is not set")
    return key


def detect_people(
    image: Image.Image,
    confidence_threshold: float = 0.35,
) -> list[PersonDetection]:
    if not isinstance(image, Image.Image):
        raise ValueError("image must be a PIL Image")

    img = image.convert("RGB")
    w, h = img.size
    scale = min(MAX_DIM / max(w, h), 1.0)
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")

    api_key = _get_api_key()
    # Finding 4: round() avoids truncation (e.g. 0.359 → 36 not 35)
    conf_pct = round(confidence_threshold * 100)
    url = f"{_API_URL}/{_MODEL_ID}?api_key={api_key}&confidence={conf_pct}"

    # Findings 1, 3, 6: timeout + try/except; raise sanitised error (from None
    # suppresses original exception so the URL with API key never surfaces)
    try:
        response = requests.post(
            url,
            data=encoded,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=_REQUEST_TIMEOUT,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.error("Roboflow API request failed: %s", type(exc).__name__)
        raise RuntimeError("People detection failed — check network and API key") from None

    data = response.json()

    # Finding 2: invert the scale so bbox coords map back to original image space
    inv_scale = 1.0 / scale if scale < 1.0 else 1.0

    detections: list[PersonDetection] = []
    for pred in data.get("predictions", []):
        if pred.get("class") != "person":
            continue
        if float(pred["confidence"]) < confidence_threshold:
            continue
        detections.append(
            PersonDetection(
                index=0,  # placeholder, assigned below
                confidence=round(float(pred["confidence"]), 3),
                bbox=BoundingBox(
                    x=float(pred["x"]) * inv_scale,
                    y=float(pred["y"]) * inv_scale,
                    width=float(pred["width"]) * inv_scale,
                    height=float(pred["height"]) * inv_scale,
                ),
            )
        )

    detections.sort(key=lambda d: d.bbox.y)
    # Finding 5: use model_copy instead of mutating Pydantic model in place
    detections = [
        det.model_copy(update={"index": i})
        for i, det in enumerate(detections, start=1)
    ]

    return detections
