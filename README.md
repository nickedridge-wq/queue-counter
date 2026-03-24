# Queue Counter

A real-time queue monitoring tool built with Streamlit and Roboflow. Upload a photo or use your webcam to detect people, count the queue, and estimate wait time based on configurable venue scenarios.

## Features

- Person detection via Roboflow's COCO model (no local GPU required)
- Wait-time estimation for configurable scenarios (supermarket, coffee shop, fast food, DMV, custom)
- Capacity utilisation tracking with OK / WARNING / CRITICAL tiers
- Session history with CSV export
- Annotated output image with numbered bounding boxes

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/your-username/queue-counter.git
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

## Configuration

All settings are available in the sidebar at runtime:

| Setting | Description |
|---------|-------------|
| Scenario | Service-time preset (affects wait estimate) |
| Detection confidence | Minimum confidence threshold for person detections |
| Max venue capacity | Enables capacity utilisation display (0 = disabled) |
| Alert threshold | Triggers a banner when count exceeds this value (0 = disabled) |

## Tech stack

- [Streamlit](https://streamlit.io) — UI
- [Roboflow](https://roboflow.com) — hosted person detection (COCO model)
- [Pillow](https://python-pillow.org) — image processing
- [Pydantic](https://docs.pydantic.dev) — data validation

## License

MIT
