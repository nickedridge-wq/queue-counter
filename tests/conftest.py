# Finding 7: removed sys.path.insert hack — pyproject.toml handles package resolution
import numpy as np
import pytest
from PIL import Image

from schemas.detection import BoundingBox, PersonDetection  # used by sample_detections fixture


@pytest.fixture
def blank_image():
    return Image.fromarray(np.zeros((480, 640, 3), dtype=np.uint8))


@pytest.fixture
def sample_detections():
    return [
        PersonDetection(index=1, confidence=0.91, bbox=BoundingBox(x=100, y=50, width=60, height=120)),
        PersonDetection(index=2, confidence=0.75, bbox=BoundingBox(x=200, y=150, width=55, height=115)),
        PersonDetection(index=3, confidence=0.60, bbox=BoundingBox(x=300, y=300, width=65, height=125)),
    ]


# Finding 16: shared make_detections helper lives in tests/helpers.py (importable module)
