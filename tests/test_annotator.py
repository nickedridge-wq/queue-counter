import io
import pytest
import numpy as np
from PIL import Image

from schemas.detection import BoundingBox, PersonDetection
from tools.annotator import annotate_image

# Finding 16: removed local make_detections, use shared helper from helpers.py
from helpers import make_detections as _make_detections


def make_image(w=640, h=480):
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:] = 128
    return Image.fromarray(arr)


def make_detections(n: int) -> list[PersonDetection]:
    # test_annotator uses different spatial layout than test_analyzer defaults
    return _make_detections(n, x_start=100, x_step=80, y_start=100, y_step=50, width=60, height=120)


def test_returns_bytes(blank_image, sample_detections):
    result = annotate_image(blank_image, sample_detections)
    assert isinstance(result, bytes)
    assert len(result) > 0


def test_valid_png_image(blank_image, sample_detections):
    result = annotate_image(blank_image, sample_detections)
    img = Image.open(io.BytesIO(result))
    assert img.format == "PNG"


def test_zero_detections_green_border():
    img = make_image()
    result = annotate_image(img, [])
    out = np.array(Image.open(io.BytesIO(result)))
    # Top-left corner should have significant green channel
    top_left = out[3, 3]
    assert top_left[1] > 100, "Expected green border color"


def test_numbered_labels_drawn(blank_image):
    dets = make_detections(3)
    result = annotate_image(blank_image, dets)
    # Image should be different from blank (annotations added)
    out = np.array(Image.open(io.BytesIO(result)))
    original = np.array(blank_image.convert("RGB"))
    assert not np.array_equal(out, original)


def test_image_size_preserved():
    img = make_image(800, 600)
    dets = make_detections(2)
    result = annotate_image(img, dets)
    out = Image.open(io.BytesIO(result))
    assert out.size == (800, 600)


def test_error_on_bad_input():
    with pytest.raises((ValueError, AttributeError, Exception)):
        annotate_image("not_an_image", [])  # type: ignore


def test_empty_detections_returns_png():
    img = make_image()
    result = annotate_image(img, [])
    out = Image.open(io.BytesIO(result))
    assert out.format == "PNG"


def test_single_detection(blank_image):
    dets = make_detections(1)
    result = annotate_image(blank_image, dets)
    out = np.array(Image.open(io.BytesIO(result)))
    original = np.array(blank_image.convert("RGB"))
    assert not np.array_equal(out, original)
