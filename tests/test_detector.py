# Finding 15: removed unused `import json`
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
from PIL import Image


def _mock_response(predictions: list[dict]) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {"predictions": predictions}
    return resp


def _person(conf: float, x: float, y: float, w: float = 60, h: float = 120) -> dict:
    return {"class": "person", "confidence": conf, "x": x, "y": y, "width": w, "height": h}


def _other(conf: float) -> dict:
    return {"class": "car", "confidence": conf, "x": 100, "y": 100, "width": 60, "height": 40}


@pytest.fixture(autouse=True)
def set_api_key(monkeypatch):
    monkeypatch.setenv("ROBOFLOW_API_KEY", "test-key")


def test_filters_person_class_only(blank_image):
    from tools.detector import detect_people
    preds = [_person(0.90, 40, 75), _other(0.95), _other(0.88)]
    with patch("tools.detector.requests.post", return_value=_mock_response(preds)):
        results = detect_people(blank_image)
    assert len(results) == 1
    assert results[0].confidence == pytest.approx(0.90, abs=0.01)


def test_confidence_filter(blank_image):
    from tools.detector import detect_people
    preds = [_person(0.90, 40, 75), _person(0.20, 230, 255), _person(0.35, 330, 105)]
    with patch("tools.detector.requests.post", return_value=_mock_response(preds)):
        results = detect_people(blank_image, confidence_threshold=0.35)
    assert len(results) == 2
    assert all(d.confidence >= 0.35 for d in results)


def test_empty_result(blank_image):
    from tools.detector import detect_people
    with patch("tools.detector.requests.post", return_value=_mock_response([])):
        results = detect_people(blank_image)
    assert results == []


def test_sorted_top_to_bottom(blank_image):
    from tools.detector import detect_people
    preds = [_person(0.80, 40, 365), _person(0.85, 40, 75), _person(0.75, 40, 215)]
    with patch("tools.detector.requests.post", return_value=_mock_response(preds)):
        results = detect_people(blank_image)
    ys = [d.bbox.y for d in results]
    assert ys == sorted(ys)


def test_indices_are_1_based(blank_image):
    from tools.detector import detect_people
    preds = [_person(0.80, 40, 75), _person(0.85, 40, 215)]
    with patch("tools.detector.requests.post", return_value=_mock_response(preds)):
        results = detect_people(blank_image)
    assert [d.index for d in results] == [1, 2]


def test_image_decode_error():
    from tools.detector import detect_people
    with pytest.raises(Exception):
        detect_people("not_an_image")  # type: ignore


def test_no_predictions_key(blank_image):
    from tools.detector import detect_people
    resp = MagicMock()
    resp.raise_for_status = MagicMock()
    resp.json.return_value = {}
    with patch("tools.detector.requests.post", return_value=resp):
        results = detect_people(blank_image)
    assert results == []


# --- New tests for API failure modes (Finding 3 / HIGH) ---

def test_api_connection_error(blank_image):
    from tools.detector import detect_people
    with patch("tools.detector.requests.post", side_effect=requests.ConnectionError("unreachable")):
        with pytest.raises(RuntimeError, match="People detection failed"):
            detect_people(blank_image)


def test_api_timeout_error(blank_image):
    from tools.detector import detect_people
    with patch("tools.detector.requests.post", side_effect=requests.Timeout("timed out")):
        with pytest.raises(RuntimeError, match="People detection failed"):
            detect_people(blank_image)


def test_api_http_error(blank_image):
    from tools.detector import detect_people
    resp = MagicMock()
    resp.raise_for_status.side_effect = requests.HTTPError("500 Server Error")
    with patch("tools.detector.requests.post", return_value=resp):
        with pytest.raises(RuntimeError, match="People detection failed"):
            detect_people(blank_image)


def test_exception_does_not_leak_api_key(blank_image):
    """API key must never appear in the raised exception message (Finding 1)."""
    from tools.detector import detect_people
    with patch("tools.detector.requests.post", side_effect=requests.ConnectionError("fail")):
        try:
            detect_people(blank_image)
            pytest.fail("Expected RuntimeError")
        except RuntimeError as exc:
            assert "test-key" not in str(exc)
            assert exc.__cause__ is None  # from None suppresses the exception chain


# --- New test for bounding box scaling bug (Finding 2 / HIGH) ---

def test_large_image_bbox_scaling():
    """Bounding box coords from a downscaled API call must be mapped back to original size."""
    from tools.detector import detect_people, MAX_DIM

    # 2560×1920 image → scale = 1280/2560 = 0.5, inv_scale = 2.0
    big = Image.fromarray(np.zeros((1920, 2560, 3), dtype=np.uint8))

    # API returns a person at (100, 200) in the resized (1280×960) space
    preds = [_person(0.90, 100, 200, 60, 120)]
    with patch("tools.detector.requests.post", return_value=_mock_response(preds)):
        results = detect_people(big)

    assert len(results) == 1
    det = results[0]
    # All coords should be scaled back up by 2×
    assert det.bbox.x == pytest.approx(200.0, abs=1.0)
    assert det.bbox.y == pytest.approx(400.0, abs=1.0)
    assert det.bbox.width == pytest.approx(120.0, abs=1.0)
    assert det.bbox.height == pytest.approx(240.0, abs=1.0)
