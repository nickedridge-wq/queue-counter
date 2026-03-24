# Finding 7: removed sys.path.insert hack — use pyproject.toml + pip install -e .
from dotenv import load_dotenv
load_dotenv()

import csv
import io
from datetime import datetime

import pandas as pd
import streamlit as st
from PIL import Image

from schemas.detection import SessionEntry
from tools.detector import detect_people
from tools.analyzer import analyze_queue, compute_capacity_status, SCENARIO_PRESETS
from tools.annotator import annotate_image

st.set_page_config(page_title="Queue Length Estimator", page_icon="🧍", layout="wide")
st.title("🧍 Queue Length Estimator")
st.caption("Upload a photo or use your webcam to count people and estimate wait time.")

# Sidebar
with st.sidebar:
    st.header("Settings")
    scenario = st.selectbox("Scenario", list(SCENARIO_PRESETS.keys()), index=1)
    custom_seconds = None
    if scenario == "Custom":
        custom_seconds = st.slider("Seconds per person", min_value=10, max_value=600, value=120, step=10)
    confidence = st.slider("Detection confidence", min_value=0.1, max_value=0.9, value=0.35, step=0.05)
    st.divider()
    max_capacity = st.number_input("Max venue capacity (0 = disabled)", min_value=0, max_value=10000, value=0, step=10)
    alert_threshold = st.number_input("Alert when count exceeds (0 = disabled)", min_value=0, max_value=500, value=0, step=1)

# Session state
if "history" not in st.session_state:
    st.session_state.history = []

tab_webcam, tab_upload = st.tabs(["📷 Webcam", "📁 Upload"])


# Finding 10: cache API calls keyed on image bytes + confidence threshold
@st.cache_data(show_spinner=False)
def _cached_detect(image_bytes: bytes, confidence_threshold: float) -> list:
    img = Image.open(io.BytesIO(image_bytes))
    return detect_people(img, confidence_threshold=confidence_threshold)


# Finding 8: explicit parameters instead of closure over sidebar globals
def process_image(
    img: Image.Image,
    scenario: str,
    custom_seconds: int | None,
    confidence: float,
    max_capacity: int,
    alert_threshold: int,
) -> None:
    with st.spinner("Detecting people..."):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        try:
            detections = _cached_detect(buf.getvalue(), confidence)
        except RuntimeError as exc:
            st.error(str(exc))
            return
        analysis = analyze_queue(detections, scenario=scenario, custom_service_seconds=custom_seconds)
        annotated_bytes = annotate_image(img, detections)

    count = analysis.count

    # Capacity status
    capacity_status = compute_capacity_status(count, max_capacity) if max_capacity > 0 else None

    # Alert banner
    if alert_threshold > 0 and count > alert_threshold:
        st.error(f"🚨 Alert: {count} people detected — exceeds threshold of {alert_threshold}!")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.image(annotated_bytes, caption="Annotated image", use_container_width=True)

    with col2:
        st.metric("People in queue", count)
        st.metric("Estimated wait", f"{analysis.wait_minutes} min")
        st.info(analysis.recommendation)
        st.caption(f"**Scenario:** {analysis.scenario} ({analysis.avg_service_seconds}s/person)")

        if capacity_status is not None:
            tier_colours = {"OK": "🟢", "WARNING": "🟡", "CRITICAL": "🔴"}
            # Finding 12: .get() with fallback avoids KeyError on unexpected tier
            icon = tier_colours.get(capacity_status.tier, "❓")
            st.markdown(f"**Capacity: {icon} {capacity_status.tier}**")
            st.progress(min(capacity_status.utilisation_pct / 100, 1.0))
            st.caption(f"{count} / {max_capacity} people ({capacity_status.utilisation_pct}%)")

        if detections:
            with st.expander("Per-person confidence"):
                confidences = [det.confidence for det in detections]
                st.bar_chart({"confidence": confidences})
                for det in detections:
                    st.write(f"Person {det.index}: {det.confidence:.1%}")

    # Append to session history
    st.session_state.history.append(
        SessionEntry(
            timestamp=datetime.now(),
            count=count,
            wait_minutes=analysis.wait_minutes,
            scenario=analysis.scenario,
            capacity_pct=capacity_status.utilisation_pct if capacity_status else None,
        )
    )


# Finding 9: each tab only calls process_image when its widget has a value.
# If both widgets have input simultaneously both are processed — accepted behaviour.
with tab_upload:
    uploaded = st.file_uploader("Upload a queue photo", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        img = Image.open(uploaded)
        process_image(img, scenario, custom_seconds, confidence, int(max_capacity), int(alert_threshold))

with tab_webcam:
    cam_image = st.camera_input("Take a photo")
    if cam_image:
        img = Image.open(cam_image)
        process_image(img, scenario, custom_seconds, confidence, int(max_capacity), int(alert_threshold))

# Session History
if st.session_state.history:
    st.divider()
    st.subheader("📊 Session History")

    history = st.session_state.history
    counts = [e.count for e in history]
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Readings", len(history))
    col_b.metric("Peak count", max(counts))
    col_c.metric("Avg count", f"{sum(counts) / len(counts):.1f}")

    # Finding 13: use microsecond timestamps to avoid collisions when two readings
    # land within the same second (dict comprehension would silently drop one)
    chart_df = pd.DataFrame(
        [{"time": e.timestamp.strftime("%H:%M:%S.%f")[:12], "count": e.count} for e in history]
    ).set_index("time")
    st.line_chart(chart_df)

    # CSV export
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp", "count", "wait_minutes", "scenario", "capacity_pct"])
    for e in history:
        writer.writerow([
            e.timestamp.isoformat(),
            e.count,
            e.wait_minutes,
            e.scenario,
            e.capacity_pct if e.capacity_pct is not None else "",
        ])
    st.download_button(
        label="⬇️ Download report",
        data=buf.getvalue(),
        file_name="queue_history.csv",
        mime="text/csv",
    )
