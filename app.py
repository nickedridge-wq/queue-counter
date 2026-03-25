import io

import streamlit as st
from dotenv import load_dotenv
from PIL import Image

from schemas.detection import PersonDetection
from tools.detector import detect_people
from tools.analyzer import analyze_queue, compute_capacity_status, SCENARIO_PRESETS
from tools.annotator import annotate_image

load_dotenv()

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
    confidence = st.slider("Detection confidence", min_value=0.1, max_value=0.9, value=0.45, step=0.05)
    st.divider()
    max_capacity = st.number_input("Max venue capacity (0 = disabled)", min_value=0, max_value=10000, value=0, step=10)
    alert_threshold = st.number_input("Alert when count exceeds (0 = disabled)", min_value=0, max_value=500, value=0, step=1)

tab_webcam, tab_upload = st.tabs(["📷 Webcam", "📁 Upload"])


@st.cache_data(show_spinner=False)
def _cached_detect(image_bytes: bytes, confidence_threshold: float) -> list[PersonDetection]:
    img = Image.open(io.BytesIO(image_bytes))
    return detect_people(img, confidence_threshold=confidence_threshold)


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
