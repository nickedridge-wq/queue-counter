# Queue Counter

A real-time queue monitoring tool built with [Streamlit](https://streamlit.io) and the [Roboflow Inference SDK](https://github.com/roboflow/inference). Upload a photo or use your webcam to detect people, count the queue, and estimate wait time based on configurable venue scenarios.

![Demo](docs/demo.png)

## Features

- Person detection via the Roboflow Inference SDK (COCO v40 model, no GPU required)
- Wait-time estimation for configurable scenarios (supermarket, coffee shop, fast food, DMV, custom)
- Capacity utilisation tracking with OK / WARNING / CRITICAL tiers
- Count-based alert banners

- Annotated output image with numbered bounding boxes

## Why Roboflow?

Using the Roboflow Inference SDK rather than raw HTTP calls gives several advantages for this project:

- **No GPU required** — inference runs on Roboflow's hosted servers; the app works from any machine
- **PIL image support** — the SDK accepts PIL Images directly, eliminating manual base64 encoding
- **Built-in class filtering** — `class_filter=["person"]` scopes inference to people only at the API level
- **Confidence configuration** — `InferenceConfiguration(confidence_threshold=...)` passes the threshold to the server rather than building raw query strings
- **API key safety** — the SDK automatically redacts API keys from error messages and logs
- **Model versioning** — swapping to a custom-trained model is a one-line change: `model_id="my-workspace/my-model/1"`

## Architecture

```
Image (PIL)
    │
    ▼
Roboflow Inference SDK (InferenceHTTPClient)
    │  • class_filter=["person"]
    │  • confidence_threshold
    │  • hosted on detect.roboflow.com
    ▼
Person detections (list of bounding boxes + confidence scores)
    │
    ├─▶ analyzer.py   →  wait_minutes, recommendation, capacity tier
    └─▶ annotator.py  →  annotated PNG (bounding boxes + labels)
    │
    ▼
Streamlit UI (metrics, annotated image, alerts, capacity tracking)
```

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/nickedridge-wq/queue-counter.git
cd queue-counter
```

### 2. Install dependencies

```bash
pip install -e ".[dev]"
```

### 3. Configure your API key

Get a free API key from [Roboflow](https://roboflow.com), then:

```bash
cp .env.example .env
# Edit .env and paste your key
```

### 4. Run the app

```bash
streamlit run app.py
```

## Running tests

```bash
pytest -v
```

39 tests covering detection filtering, wait-time math, capacity tiers, API error handling, and annotator output.

## Configuration

All settings are available in the sidebar at runtime:

| Setting | Description |
|---------|-------------|
| Scenario | Service-time preset that drives wait estimate |
| Detection confidence | Minimum confidence threshold passed to the Roboflow API |
| Max venue capacity | Enables capacity utilisation display (0 = disabled) |
| Alert threshold | Triggers a warning banner when count exceeds this value (0 = disabled) |

## Model

This project uses Roboflow's hosted [COCO v40](https://universe.roboflow.com/microsoft/coco) model for person detection (YOLOv8, July 2025 deployment — significantly more accurate than earlier COCO versions).

**Production upgrade path:** [RF-DETR](https://blog.roboflow.com/rf-detr/) is Roboflow's transformer-based detector that achieves state-of-the-art accuracy on COCO (53–55 mAP). Fine-tuning RF-DETR on a custom crowd/queue dataset would give the highest accuracy for this use case. To swap in any custom-trained model, update `_MODEL_ID` in `tools/detector.py`:

```python
_MODEL_ID = "your-workspace/your-model/1"
```

## Tech stack

| Component | Library |
|-----------|---------|
| UI | [Streamlit](https://streamlit.io) ≥ 1.30 |
| Inference | [Roboflow Inference SDK](https://github.com/roboflow/inference) |
| Image processing | [Pillow](https://python-pillow.org) ≥ 10.0 |
| Data validation | [Pydantic](https://docs.pydantic.dev) v2 |
| Testing | [pytest](https://pytest.org) |

## License

MIT
