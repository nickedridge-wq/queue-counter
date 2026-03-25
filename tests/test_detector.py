from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from inference_sdk.http.errors import HTTPCallErrorError, HTTPClientError


def _mock_infer(predictions: list[dict]):
    """Return a dict matching the inference-sdk response format."""
    return {"predictions": predictions}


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
    with patch("tools.detector.InferenceHTTPClient.infer", return_value=_mock_infer(preds)):
        results = detect_people(blank_image)
    # class_filter=["person"] is set on the client, but our post-processing also
    # would skip non-person entries — verify only person predictions come through
    assert len(results) == 1
    assert results[0].confidence == pytest.approx(0.90, abs=0.01)


def test_confidence_filter(blank_image):
    from tools.detector import detect_people
    preds = [_person(0.90, 40, 75), _person(0.20, 230, 255), _person(0.35, 330, 105)]
    with patch("tools.detector.InferenceHTTPClient.infer", return_value=_mock_infer(preds)):
        results = detect_people(blank_image, confidence_threshold=0.35)
    assert len(results) == 2
    assert all(d.confidence >= 0.35 for d in results)


def test_empty_result(blank_image):
    from tools.detector import detect_people
    with patch("tools.detector.InferenceHTTPClient.infer", return_value=_mock_infer([])):
        results = detect_people(blank_image)
    assert results == []


def test_sorted_top_to_bottom(blank_image):
    from tools.detector import detect_people
    preds = [_person(0.80, 40, 365), _person(0.85, 40, 75), _person(0.75, 40, 215)]
    with patch("tools.detector.InferenceHTTPClient.infer", return_value=_mock_infer(preds)):
        results = detect_people(blank_image)
    ys = [d.bbox.y for d in results]
    assert ys == sorted(ys)


def test_indices_are_1_based(blank_image):
    from tools.detector import detect_people
    preds = [_person(0.80, 40, 75), _person(0.85, 40, 215)]
    with patch("tools.detector.InferenceHTTPClient.infer", return_value=_mock_infer(preds)):
        results = detect_people(blank_image)
    assert [d.index for d in results] == [1, 2]


def test_image_decode_error():
    from tools.detector import detect_people
    with pytest.raises(Exception):
        detect_people("not_an_image")  # type: ignore


def test_no_predictions_key(blank_image):
    from tools.detector import detect_people
    with patch("tools.detector.InferenceHTTPClient.infer", return_value={}):
        results = detect_people(blank_image)
    assert results == []


# --- API failure mode tests ---

def test_api_http_error(blank_image):
    from tools.detector import detect_people
    with patch(
        "tools.detector.InferenceHTTPClient.infer",
        side_effect=HTTPCallErrorError(description="500 Server Error", status_code=500, api_message="error"),
    ):
        with pytest.raises(RuntimeError, match="People detection failed"):
            detect_people(blank_image)


def test_api_connection_error(blank_image):
    from tools.detector import detect_people
    with patch(
        "tools.detector.InferenceHTTPClient.infer",
        side_effect=HTTPClientError("connection failed"),
    ):
        with pytest.raises(RuntimeError, match="People detection failed"):
            detect_people(blank_image)


def test_exception_does_not_leak_api_key(blank_image):
    """API key must never appear in the raised exception message."""
    from tools.detector import detect_people
    with patch(
        "tools.detector.InferenceHTTPClient.infer",
        side_effect=HTTPCallErrorError(description="test-key in url", status_code=403, api_message="forbidden"),
    ):
        try:
            detect_people(blank_image)
            pytest.fail("Expected RuntimeError")
        except RuntimeError as exc:
            assert "test-key" not in str(exc)
            assert exc.__cause__ is None  # from None suppresses the exception chain
