from datetime import datetime
from io import BytesIO
import json
import os
from pathlib import Path
from urllib.parse import urljoin

from PIL import Image, UnidentifiedImageError
import requests
import streamlit as st


DEFAULT_BACKEND_URL = os.getenv("HEALTHCARE_AI_BACKEND_URL", "http://127.0.0.1:8000")

FALLBACK_ARCHITECTURES = [
    {"id": "custom_cnn", "name": "Custom CNN", "type": "Custom Deep Learning Model"},
    {"id": "resnet50", "name": "ResNet50", "type": "Transfer Learning"},
    {"id": "densenet121", "name": "DenseNet121", "type": "Transfer Learning"},
    {"id": "efficientnetb0", "name": "EfficientNetB0", "type": "Transfer Learning"},
]

ARCHITECTURE_NOTES = {
    "custom_cnn": "",
    "resnet50": "",
    "densenet121": "",
    "efficientnetb0": "",
}

EVALUATION_DIR = Path("artifacts/evaluation")
MODELS_DIR = Path("artifacts/models")


st.set_page_config(
    page_title="Healthcare AI | Pneumonia Detection",
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_styles() -> None:
    """Apply clean, theme-aware clinical UI styling."""
    st.markdown(
        """
        <style>
            .block-container {
                padding-top: 1.75rem;
                padding-bottom: 2.5rem;
            }
            .hero-header {
                padding: 1.25rem 1.5rem;
                border-radius: 14px;
                border: 1px solid rgba(128, 128, 128, 0.22);
                background: linear-gradient(
                    135deg,
                    rgba(14, 165, 233, 0.10),
                    rgba(16, 185, 129, 0.06)
                );
                margin-bottom: 1rem;
            }
            .hero-title {
                font-size: 2rem;
                font-weight: 700;
                margin: 0;
                line-height: 1.2;
            }
            .hero-subtitle {
                margin: 0.35rem 0 0 0;
                opacity: 0.85;
                font-size: 1rem;
            }
            .status-pill {
                display: inline-block;
                padding: 0.22rem 0.65rem;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
            }
            .status-online {
                background: rgba(16, 185, 129, 0.16);
                color: #10b981;
                border: 1px solid rgba(16, 185, 129, 0.35);
            }
            .status-offline {
                background: rgba(239, 68, 68, 0.16);
                color: #ef4444;
                border: 1px solid rgba(239, 68, 68, 0.35);
            }
            .verdict-card {
                padding: 1.1rem 1.25rem;
                border-radius: 12px;
                margin-bottom: 1rem;
            }
            .verdict-normal {
                background: rgba(16, 185, 129, 0.12);
                border: 1px solid rgba(16, 185, 129, 0.40);
            }
            .verdict-pneumonia {
                background: rgba(239, 68, 68, 0.12);
                border: 1px solid rgba(239, 68, 68, 0.40);
            }
            .verdict-label {
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                opacity: 0.8;
                margin: 0;
            }
            .verdict-value {
                font-size: 1.65rem;
                font-weight: 700;
                margin: 0.15rem 0 0.25rem 0;
            }
            .verdict-meta {
                font-size: 0.9rem;
                opacity: 0.85;
                margin: 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(ttl=15, show_spinner=False)
def fetch_backend_info(backend_url: str) -> tuple[bool, list[dict]]:
    """Check backend health and retrieve available architectures."""
    base_url = backend_url.rstrip("/")
    try:
        health_resp = requests.get(f"{base_url}/api/health", timeout=1.5)
        is_healthy = health_resp.status_code == 200
    except requests.exceptions.RequestException:
        return False, FALLBACK_ARCHITECTURES

    if not is_healthy:
        return False, FALLBACK_ARCHITECTURES

    try:
        arch_resp = requests.get(f"{base_url}/api/architectures", timeout=1.5)
        if arch_resp.status_code == 200:
            payload = arch_resp.json()
            architectures = payload.get("architectures")
            if isinstance(architectures, list) and architectures:
                return True, architectures
    except (requests.exceptions.RequestException, ValueError):
        pass

    return True, FALLBACK_ARCHITECTURES


def extract_image_metadata(file_bytes: bytes) -> dict | None:
    """Read image dimensions, format, and color mode for preview metadata."""
    try:
        with Image.open(BytesIO(file_bytes)) as img:
            return {
                "width": img.width,
                "height": img.height,
                "format": img.format or "Unknown",
                "mode": img.mode,
                "size_kb": len(file_bytes) / 1024.0,
            }
    except (UnidentifiedImageError, OSError):
        return None


def resolve_visualization_url(backend_url: str, visualization_url: str) -> str:
    """Convert relative backend static paths into full URLs."""
    if visualization_url.startswith("/"):
        return urljoin(f"{backend_url.rstrip('/')}/", visualization_url.lstrip("/"))
    return visualization_url


def run_prediction(
    backend_url: str,
    file_name: str,
    file_bytes: bytes,
    file_type: str,
    architecture_id: str,
) -> tuple[dict | None, bytes | None, str | None, str | None]:
    """Send image to FastAPI prediction endpoint and fetch its Grad-CAM image."""
    predict_url = f"{backend_url.rstrip('/')}/api/predict"
    files = {"file": (file_name, file_bytes, file_type or "application/octet-stream")}
    data = {"architecture": architecture_id}

    try:
        response = requests.post(predict_url, files=files, data=data, timeout=180)
    except requests.exceptions.ConnectionError:
        return None, None, None, "Could not connect to the FastAPI backend. Ensure the server is running."
    except requests.exceptions.Timeout:
        return None, None, None, "Prediction timed out. Try again or check backend logs."
    except requests.exceptions.RequestException as exc:
        return None, None, None, f"Prediction request failed: {exc}"

    if response.status_code != 200:
        detail = None
        try:
            payload = response.json()
            detail = payload.get("detail") or payload.get("message") or str(payload)
        except ValueError:
            detail = response.text
        return None, None, None, f"Prediction failed (HTTP {response.status_code}): {detail}"

    result = response.json()
    gradcam_bytes = None
    gradcam_error = None

    visualization_url = result.get("visualization_url")
    if visualization_url:
        full_url = resolve_visualization_url(backend_url, visualization_url)
        try:
            image_response = requests.get(full_url, timeout=30)
            image_response.raise_for_status()
            gradcam_bytes = image_response.content
        except requests.exceptions.RequestException:
            gradcam_error = "Prediction succeeded, but the Grad-CAM visualization could not be loaded."

    return result, gradcam_bytes, gradcam_error, None


def load_evaluation_metrics(architecture_id: str) -> dict | None:
    """Load saved evaluation metrics JSON for an architecture if present."""
    metrics_file = EVALUATION_DIR / architecture_id / "metrics.json"
    if not metrics_file.is_file():
        return None
    try:
        return json.loads(metrics_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def render_sidebar() -> tuple[str, dict]:
    """Render configuration sidebar and return backend URL and selected architecture."""
    with st.sidebar:
        st.header("Configuration")

        backend_url = st.text_input(
            "FastAPI Backend URL",
            value=DEFAULT_BACKEND_URL,
            help="Base URL where the FastAPI inference service is running.",
        ).strip() or DEFAULT_BACKEND_URL

        is_online, architectures = fetch_backend_info(backend_url)

        col_status, col_refresh = st.columns([2, 1])
        with col_status:
            if is_online:
                st.markdown(
                    '<span class="status-pill status-online">● Backend Online</span>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<span class="status-pill status-offline">● Backend Offline</span>',
                    unsafe_allow_html=True,
                )
        with col_refresh:
            if st.button("Refresh", width="stretch"):
                fetch_backend_info.clear()
                st.rerun()

        st.divider()

        st.subheader("Model Architecture")
        arch_by_name = {item["name"]: item for item in architectures}
        selected_name = st.selectbox(
            "Choose an architecture",
            options=list(arch_by_name.keys()),
        )
        selected_arch = arch_by_name[selected_name]
        arch_id = selected_arch["id"]

        checkpoint_exists = (MODELS_DIR / arch_id / "best_model.keras").is_file()
        st.caption(f"ID: `{arch_id}` · {selected_arch.get('type', 'Model')}")
        if checkpoint_exists:
            st.success("Checkpoint available locally", icon="✅")
        else:
            st.warning("No local checkpoint found for this model", icon="⚠️")

        note = ARCHITECTURE_NOTES.get(arch_id)
        if note:
            st.caption(note)

    return backend_url, selected_arch


def render_prediction_results(stored_state: dict) -> None:
    """Render diagnosis verdict, probability bars, and confidence summary."""
    result = stored_state["result"]
    predicted_class = result["predicted_class"]
    pneumonia_prob = min(max(float(result["pneumonia_probability"]), 0.0), 1.0)
    normal_prob = min(max(float(result["normal_probability"]), 0.0), 1.0)
    dominant_prob = pneumonia_prob if predicted_class == "PNEUMONIA" else normal_prob

    card_class = "verdict-pneumonia" if predicted_class == "PNEUMONIA" else "verdict-normal"
    icon = "🔴" if predicted_class == "PNEUMONIA" else "🟢"

    st.markdown(
        f"""
        <div class="verdict-card {card_class}">
            <p class="verdict-label">Predicted Classification</p>
            <p class="verdict-value">{icon} {predicted_class}</p>
            <p class="verdict-meta">
                Confidence: <strong>{dominant_prob * 100:.2f}%</strong> ·
                Model: <code>{result["architecture"]}</code> ·
                Decision threshold: 0.50
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_p, col_n = st.columns(2)
    with col_p:
        st.metric("Pneumonia Probability", f"{pneumonia_prob * 100:.2f}%")
        st.progress(pneumonia_prob)
    with col_n:
        st.metric("Normal Probability", f"{normal_prob * 100:.2f}%")
        st.progress(normal_prob)

    margin = abs(pneumonia_prob - 0.5) * 200.0
    st.caption(
        f"Margin from decision boundary: **{margin:.1f}%** "
        f"({'high certainty' if margin >= 40 else 'moderate certainty' if margin >= 15 else 'borderline prediction'})."
    )


def render_gradcam_tab(stored_state: dict | None, file_stem: str, architecture_id: str) -> None:
    """Render the full-width Grad-CAM explainability panel and download control."""
    if stored_state is None:
        st.info("Upload an X-ray and click **Analyze X-ray** to generate the Grad-CAM visualization.")
        return

    gradcam_bytes = stored_state.get("gradcam_bytes")
    gradcam_error = stored_state.get("gradcam_error")

    if gradcam_bytes:
        try:
            st.image(
                BytesIO(gradcam_bytes),
                caption="Grad-CAM Explainability (Original X-ray · Heatmap · Overlay)",
                width="stretch",
            )
            col_info, col_dl = st.columns([3, 1])
            with col_info:
                st.caption(
                    "Warm regions (red/yellow) indicate image areas with stronger positive gradient "
                    "influence on the predicted class. Use alongside clinical judgment."
                )
            with col_dl:
                st.download_button(
                    label="Download Grad-CAM PNG",
                    data=gradcam_bytes,
                    file_name=f"{file_stem}_{architecture_id}_gradcam.png",
                    mime="image/png",
                    width="stretch",
                )
        except Exception:
            st.warning("Prediction succeeded, but the Grad-CAM visualization image could not be rendered.")
    elif gradcam_error:
        st.warning(gradcam_error)
    else:
        st.info("No Grad-CAM visualization was returned by the backend.")



def render_history_tab() -> None:
    """Display predictions recorded during the current browser session."""
    history = st.session_state.get("prediction_history", [])
    if not history:
        st.info("No predictions recorded in this session yet.")
        return

    st.dataframe(history, width="stretch", hide_index=True)
    if st.button("Clear Session History"):
        st.session_state["prediction_history"] = []
        st.rerun()


def main() -> None:
    inject_custom_styles()

    st.markdown(
        """
        <div class="hero-header">
            <h1 class="hero-title">🩻 Healthcare AI — Chest X-ray Pneumonia Detection</h1>
            <p class="hero-subtitle">
                Upload a frontal chest radiograph, select a deep learning architecture, and inspect
                class probabilities with Grad-CAM visual explainability.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    backend_url, selected_arch = render_sidebar()
    architecture_id = selected_arch["id"]

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    left_col, right_col = st.columns([1.0, 1.3], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("1. Chest X-ray Input")
            uploaded_file = st.file_uploader(
                "Upload a chest X-ray image (JPG, JPEG, PNG)",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=False,
            )

            if uploaded_file is not None:
                file_bytes = uploaded_file.getvalue()
                st.image(
                    BytesIO(file_bytes),
                    caption=uploaded_file.name,
                    width="stretch",
                )

                meta = extract_image_metadata(file_bytes)
                if meta:
                    c1, c2, c3 = st.columns(3)
                    c1.caption(f"**Dimensions:** {meta['width']}×{meta['height']}")
                    c2.caption(f"**Format / Mode:** {meta['format']} ({meta['mode']})")
                    c3.caption(f"**Size:** {meta['size_kb']:.1f} KB")

                analyze_clicked = st.button(
                    f"Analyze X-ray with {selected_arch['name']}",
                    type="primary",
                    width="stretch",
                )
            else:
                file_bytes = b""
                analyze_clicked = False

    with right_col:
        with st.container(border=True):
            st.subheader("2. Diagnostic Prediction")

            if uploaded_file is None:
                st.session_state.pop("prediction_state", None)
                st.info(
                    "Prediction confidence, class decision, and Grad-CAM attribution "
                    "will appear here once you run an analysis."
                )
                stored_state = None
            else:
                current_input_key = (uploaded_file.name, len(file_bytes), architecture_id)
                stored_state = st.session_state.get("prediction_state")
                if stored_state and stored_state.get("input_key") != current_input_key:
                    st.session_state.pop("prediction_state", None)
                    stored_state = None

                if analyze_clicked:
                    with st.spinner(f"Running {selected_arch['name']} inference & Grad-CAM..."):
                        result, gradcam_bytes, gradcam_error, error_msg = run_prediction(
                            backend_url=backend_url,
                            file_name=uploaded_file.name,
                            file_bytes=file_bytes,
                            file_type=uploaded_file.type,
                            architecture_id=architecture_id,
                        )

                    if error_msg:
                        st.session_state.pop("prediction_state", None)
                        stored_state = None
                        st.error(error_msg)
                    elif result is not None:
                        stored_state = {
                            "input_key": current_input_key,
                            "result": result,
                            "gradcam_bytes": gradcam_bytes,
                            "gradcam_error": gradcam_error,
                        }
                        st.session_state["prediction_state"] = stored_state
                        st.session_state["prediction_history"].insert(
                            0,
                            {
                                "Time": datetime.now().strftime("%H:%M:%S"),
                                "Image": uploaded_file.name,
                                "Architecture": selected_arch["name"],
                                "Prediction": result["predicted_class"],
                                "Pneumonia %": f"{float(result['pneumonia_probability']) * 100:.2f}%",
                                "Normal %": f"{float(result['normal_probability']) * 100:.2f}%",
                            },
                        )

                if stored_state is not None:
                    render_prediction_results(stored_state)
                elif not analyze_clicked:
                    st.info(
                        f"Ready to analyze **{uploaded_file.name}** with **{selected_arch['name']}**. "
                        "Click **Analyze X-ray** on the left."
                    )

    st.divider()

    tab_gradcam,tab_history = st.tabs(
        ["🔍 Grad-CAM Explainability", "🕒 Session History"]
    )

    with tab_gradcam:
        file_stem = Path(uploaded_file.name).stem if uploaded_file is not None else "xray"
        render_gradcam_tab(stored_state, file_stem, architecture_id)

    with tab_history:
        render_history_tab()


if __name__ == "__main__":
    main()
