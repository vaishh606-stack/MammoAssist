from __future__ import annotations

import io
import json
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

from mammoassist.audit import append_review_event, read_recent_events
from mammoassist.model_runtime import ResearchOnnxRuntime
from mammoassist.integrations.orthanc import OrthancClient

try:
    import pydicom
    from pydicom.dataset import Dataset
except ImportError:  # DICOM support is optional until pydicom is installed.
    pydicom = None
    Dataset = Any

APP_TITLE = "MammoAssist | Research Prototype"
VIEW_SLOTS = ("LCC", "LMLO", "RCC", "RMLO")
ALLOWED_EXTENSIONS = ["png", "jpg", "jpeg", "tif", "tiff", "dcm", "dicom"]

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🩻",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

      /* Lock the dashboard to a readable light canvas, even when the browser is in dark mode. */
      :root { color-scheme: light; }
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp,
      [data-testid="stAppViewContainer"],
      [data-testid="stMain"],
      .main .block-container {
        background: #f4f6fa !important;
        color: #17263b !important;
      }
      .stApp { color-scheme: light; }

      /* Explicit text colours prevent white-on-white text if a dark theme is inherited. */
      [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"],
      [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] p,
      [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] li,
      [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] strong,
      [data-testid="stAppViewContainer"] [data-testid="stMarkdownContainer"] em,
      [data-testid="stAppViewContainer"] [data-testid="stWidgetLabel"],
      [data-testid="stAppViewContainer"] label,
      [data-testid="stAppViewContainer"] .stCaption,
      [data-testid="stAppViewContainer"] [data-testid="stCaptionContainer"] {
        color: #17263b !important;
      }
      [data-testid="stAppViewContainer"] h1,
      [data-testid="stAppViewContainer"] h2,
      [data-testid="stAppViewContainer"] h3,
      [data-testid="stAppViewContainer"] h4,
      [data-testid="stAppViewContainer"] h5,
      [data-testid="stAppViewContainer"] h6 {
        color: #17263b !important;
        font-family: 'Manrope', sans-serif !important;
      }
      [data-testid="stAppViewContainer"] input,
      [data-testid="stAppViewContainer"] textarea,
      [data-testid="stAppViewContainer"] [data-baseweb="select"] * {
        color: #17263b !important;
        background-color: #ffffff;
      }
      [data-testid="stAppViewContainer"] [data-testid="stDataFrame"] * {
        color: #17263b;
      }

      [data-testid="stSidebar"] {
        background: #101a2b !important;
        color: #e9eef8 !important;
        color-scheme: dark;
      }
      [data-testid="stSidebar"] * {
        color: #e9eef8 !important;
      }
      /* Streamlit radio option labels are rendered by BaseWeb and can keep
         their default dark text even when the sidebar container is dark. */
      [data-testid="stSidebar"] [data-testid="stRadio"] label,
      [data-testid="stSidebar"] [data-testid="stRadio"] label *,
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"],
      [data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] *,
      [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stMarkdownContainer"],
      [data-testid="stSidebar"] [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p,
      [data-testid="stSidebar"] [data-testid="stRadio"] span {
        color: #f1f5fb !important;
        -webkit-text-fill-color: #f1f5fb !important;
        opacity: 1 !important;
      }
      [data-testid="stSidebar"] [data-testid="stWidgetLabel"],
      [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
      [data-testid="stSidebar"] h1,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3,
      [data-testid="stSidebar"] .stCaption,
      [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
        color: #e9eef8 !important;
        -webkit-text-fill-color: #e9eef8 !important;
      }
      /* Keep any select input readable if one is added to the sidebar. */
      [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #142033 !important;
        -webkit-text-fill-color: #142033 !important;
      }

      .hero { background: linear-gradient(120deg,#14253d 0%,#213d5c 65%,#285b70 100%);
              border-radius: 20px; padding: 26px 30px; color: white; margin-bottom: 18px; }
      .hero h1 { font-family: 'Manrope', sans-serif; font-size: 30px; line-height: 1.15; margin: 0 0 8px 0; color: white !important; }
      .hero p { color: #d6e3f1 !important; margin: 0; font-size: 14px; }
      .eyebrow { color: #8bd5cc !important; font-size: 11px; font-weight: 700; letter-spacing: 1.6px; text-transform: uppercase; margin-bottom: 9px; }
      .pill { display: inline-block; border: 1px solid rgba(255,255,255,.3); border-radius: 999px; padding: 5px 10px;
              font-size: 11px; color: #f6fcff !important; margin-top: 14px; }
      .metric { background: white; border: 1px solid #e5eaf1; border-radius: 15px; padding: 15px 17px; min-height: 91px; }
      .metric-label { color: #526176 !important; font-size: 12px; margin-bottom: 8px; }
      .metric-value { color: #17263b !important; font-family: 'Manrope',sans-serif; font-size: 24px; font-weight: 800; }
      .metric-note { color: #596a80 !important; font-size: 11px; margin-top: 3px; }
      .panel { background: white; border: 1px solid #e5eaf1; border-radius: 16px; padding: 18px 20px; }
      .panel-title { font-family: 'Manrope',sans-serif; color: #17263b !important; font-size: 17px; font-weight: 800; margin-bottom: 3px; }
      .muted { color: #526176 !important; font-size: 12px; }
      .view-label { font-size: 12px; font-weight: 700; color: #344761 !important; letter-spacing: .4px; margin: 3px 0 7px 2px; }
      .view-frame { background: #0c1421; border-radius: 12px; padding: 7px; }
      .notice { background: #fff8e8; border: 1px solid #f4dfad; color: #684b12 !important; padding: 12px 14px; border-radius: 12px; font-size: 12px; }
      .safe { background: #edf7f6; border: 1px solid #cde8e4; color: #174b46 !important; padding: 12px 14px; border-radius: 12px; font-size: 12px; }
      div[data-testid="stMetric"] { background: white; border: 1px solid #e5eaf1; padding: 13px; border-radius: 14px; }
      .stButton > button { border-radius: 10px; font-weight: 700; }
      footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


def normalize_pixels(array: np.ndarray, invert: bool = False) -> np.ndarray:
    """Convert a 2-D medical image array to displayable 8-bit grayscale."""
    arr = np.asarray(array)
    if arr.ndim > 2:
        # Handle multi-frame images conservatively by showing the first frame.
        arr = arr[0]
    arr = np.squeeze(arr)
    if arr.ndim != 2:
        raise ValueError("Expected a 2-D image or multi-frame image with 2-D frames.")
    arr = arr.astype(np.float32, copy=False)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    low, high = np.percentile(arr, [1, 99.5])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low:
        low, high = float(np.min(arr)), float(np.max(arr))
    if high <= low:
        return np.zeros(arr.shape, dtype=np.uint8)
    arr = np.clip((arr - low) / (high - low), 0, 1)
    if invert:
        arr = 1.0 - arr
    return (arr * 255).astype(np.uint8)


def read_upload(uploaded_file, assigned_slot: str) -> dict[str, Any]:
    """Decode one uploaded image in memory; do not persist source files or PHI."""
    raw = uploaded_file.getvalue()
    name = uploaded_file.name
    suffix = Path(name).suffix.lower()
    digest = hashlib.sha256(raw).hexdigest()[:12]
    meta: dict[str, Any] = {
        "assigned_view": assigned_slot,
        "file_name": name,
        "file_hash": digest,
        "rows": None,
        "columns": None,
        "dicom_laterality": "Not available",
        "dicom_view_position": "Not available",
        "format": suffix.lstrip(".").upper() or "IMAGE",
        "flags": [],
    }

    is_dicom = suffix in {".dcm", ".dicom"} or raw[128:132] == b"DICM"
    if is_dicom:
        if pydicom is None:
            raise RuntimeError("DICOM support needs pydicom. Install it with: pip install pydicom")
        ds = pydicom.dcmread(io.BytesIO(raw), force=True)
        if not hasattr(ds, "PixelData"):
            raise ValueError("This DICOM file does not contain pixel data.")
        pixels = ds.pixel_array
        slope = float(getattr(ds, "RescaleSlope", 1) or 1)
        intercept = float(getattr(ds, "RescaleIntercept", 0) or 0)
        pixels = pixels.astype(np.float32) * slope + intercept
        photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
        image_array = normalize_pixels(pixels, invert=(photometric == "MONOCHROME1"))
        meta["dicom_laterality"] = str(getattr(ds, "ImageLaterality", getattr(ds, "Laterality", "Not available")))
        meta["dicom_view_position"] = str(getattr(ds, "ViewPosition", "Not available"))
        meta["rows"] = int(getattr(ds, "Rows", image_array.shape[0]))
        meta["columns"] = int(getattr(ds, "Columns", image_array.shape[1]))
        meta["format"] = "DICOM"
        # Deliberately do not expose or retain any other DICOM attributes.
    else:
        image = Image.open(io.BytesIO(raw)).convert("L")
        image_array = np.asarray(image, dtype=np.uint8)
        meta["rows"], meta["columns"] = image_array.shape

    height, width = image_array.shape
    if min(height, width) < 256:
        meta["flags"].append("Low pixel dimensions for mammography research.")
    if float(np.std(image_array)) < 3.0:
        meta["flags"].append("Very low image contrast; verify source image.")
    if meta["dicom_laterality"] == "Not available" and meta["format"] == "DICOM":
        meta["flags"].append("DICOM laterality tag is unavailable; verify the assigned side.")
    if meta["dicom_view_position"] == "Not available" and meta["format"] == "DICOM":
        meta["flags"].append("DICOM view-position tag is unavailable; verify the assigned view.")

    return {"image": Image.fromarray(image_array, mode="L"), "metadata": meta}


def synthetic_mammogram(slot: str) -> Image.Image:
    """Create an abstract synthetic grayscale image for UI demonstration only."""
    seed = sum(ord(c) for c in slot) + 7
    rng = np.random.default_rng(seed)
    h, w = 512, 384
    y, x = np.mgrid[0:h, 0:w]
    xn, yn = x / w, y / h
    left_side = slot.startswith("L")
    # Abstract breast-shaped gradient, not a clinical image or anatomical simulation.
    cx = 0.62 if left_side else 0.38
    ellipse = ((xn - cx) / 0.55) ** 2 + ((yn - 0.5) / 0.57) ** 2
    tissue = np.clip(1 - ellipse, 0, 1) ** 0.55
    noise = rng.normal(0, 0.035, (h, w))
    texture = np.sin(xn * 22 + yn * 13) * 0.025 + np.cos(xn * 41 - yn * 17) * 0.016
    base = np.clip(tissue * (0.55 + texture) + noise, 0, 1)
    # Darken outside the abstract tissue silhouette.
    arr = (base * 215).astype(np.uint8)
    im = Image.fromarray(arr, mode="L").convert("RGB")
    draw = ImageDraw.Draw(im)
    draw.rounded_rectangle((10, 10, w - 10, h - 10), radius=10, outline=(70, 84, 102), width=2)
    draw.text((18, h - 28), "SYNTHETIC DEMO", fill=(195, 205, 218))
    return im


def render_metric(label: str, value: str, note: str) -> None:
    st.markdown(
        f'<div class="metric"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


if "audit_log" not in st.session_state:
    st.session_state.audit_log = []
if "review_state" not in st.session_state:
    st.session_state.review_state = "Not reviewed"
if "review_note" not in st.session_state:
    st.session_state.review_note = ""

# Sidebar navigation and data mode.
with st.sidebar:
    st.markdown("<div style='font-size:12px;font-weight:700;letter-spacing:1.8px;color:#7dd3c7'>MAMMOASSIST</div>", unsafe_allow_html=True)
    st.markdown("## Research workspace")
    page = st.radio("Workspace", ["Overview", "Case viewer", "Model & validation", "PACS & OHIF", "Audit & integration"], label_visibility="collapsed")
    st.divider()
    st.markdown("### Data source")
    data_mode = st.radio("Choose source", ["Synthetic demo case", "Upload local images"], index=0)
    st.caption("Files are processed in this running app session. Do not upload identifiable patient records.")
    st.divider()
    st.markdown("### System status")
    st.markdown("🟢 **Prototype UI**")
    st.markdown("⚪ **AI model: research scaffold**")
    st.markdown("⚪ **PACS: connection not checked**")
    st.markdown("<span style='font-size:10px;color:#aab8ca'>LOCAL RESEARCH DEMO · v0.2.2</span>", unsafe_allow_html=True)

# Header
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Clinical workflow research prototype</div>
      <h1>Mammography review workspace</h1>
      <p>Four-view image intake, basic technical quality checks and a radiologist-in-the-loop review interface.</p>
      <span class="pill">RESEARCH DEMO · NOT FOR CLINICAL USE</span>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="notice"><b>Safety notice:</b> This starter app does not contain a trained or validated breast-cancer model. '
    'It does not generate malignancy probabilities, BI-RADS assessments, diagnoses or clinical triage decisions. '
    'All demo imagery is synthetic. Do not use this prototype for patient care.</div>',
    unsafe_allow_html=True,
)
st.write("")

if page == "Overview":
    st.markdown("### Workspace overview")
    cols = st.columns(4)
    with cols[0]: render_metric("EXPECTED VIEWS", "04", "LCC · LMLO · RCC · RMLO")
    with cols[1]: render_metric("AI INFERENCE", "Off", "No validated model weights")
    with cols[2]: render_metric("PACS CONNECTION", "Offline", "Orthanc/DICOMweb not configured")
    with cols[3]: render_metric("AUDIT EVENTS", str(len(st.session_state.audit_log)), "Session log + hashed SQLite audit")

    st.write("")
    left, right = st.columns([1.35, 1])
    with left:
        st.markdown('<div class="panel"><div class="panel-title">Reading worklist</div><div class="muted">Illustrative records only · no real patient data</div></div>', unsafe_allow_html=True)
        worklist = pd.DataFrame(
            [
                {"Case ID": "DEMO-001", "Views": "4 / 4", "Image QA": "Ready for demo", "Review": "Not reviewed"},
                {"Case ID": "DEMO-002", "Views": "3 / 4", "Image QA": "Missing view", "Review": "Pending"},
                {"Case ID": "DEMO-003", "Views": "4 / 4", "Image QA": "Ready for demo", "Review": "Reviewed"},
                {"Case ID": "DEMO-004", "Views": "2 / 4", "Image QA": "Incomplete", "Review": "Pending"},
            ]
        )
        st.dataframe(worklist, use_container_width=True, hide_index=True)
    with right:
        st.markdown('<div class="panel"><div class="panel-title">Prototype capabilities</div><div class="muted">Available in this starter build</div><br/>', unsafe_allow_html=True)
        st.markdown("✅ Four-view case layout  \n✅ PNG/JPEG/TIFF/DICOM intake  \n✅ Basic laterality/view tag checks  \n✅ Persistent hashed review audit  \n✅ FastAPI/ONNX inference scaffold  \n✅ Orthanc/DICOMweb + OHIF configuration  \n✅ Experimental research-only DICOM SR writer  \n⏳ Trained/validated CADe-CADx weights")
        st.markdown("</div>", unsafe_allow_html=True)

elif page == "Case viewer":
    st.markdown("### Four-view case viewer")
    source_datasets: dict[str, Any] = {}
    if data_mode == "Synthetic demo case":
        case_id = "DEMO-001"
        st.markdown('<div class="safe">Showing abstract synthetic images to demonstrate the four-view layout. These are not mammograms and contain no diagnostic information.</div>', unsafe_allow_html=True)
        images: dict[str, Image.Image] = {slot: synthetic_mammogram(slot) for slot in VIEW_SLOTS}
        metadata: dict[str, dict[str, Any]] = {
            slot: {"assigned_view": slot, "format": "SYNTHETIC", "rows": 512, "columns": 384,
                   "dicom_laterality": "Not applicable", "dicom_view_position": "Not applicable",
                   "file_name": "generated demo image", "file_hash": "synthetic", "flags": []}
            for slot in VIEW_SLOTS
        }
    else:
        case_id = st.text_input("Research case ID (do not use a patient name or hospital ID)", value="RESEARCH-001", max_chars=40)
        st.caption("Assign one image to each standard view. Supported: PNG, JPEG, TIFF and DICOM (.dcm/.dicom).")
        uploaded: dict[str, Any] = {}
        upload_cols = st.columns(4)
        for i, slot in enumerate(VIEW_SLOTS):
            with upload_cols[i]:
                uploaded[slot] = st.file_uploader(slot, type=ALLOWED_EXTENSIONS, key=f"upload_{slot}", label_visibility="visible")
        images = {}
        metadata = {}
        errors = []
        for slot, upload in uploaded.items():
            if upload is not None:
                try:
                    decoded = read_upload(upload, slot)
                    images[slot] = decoded["image"]
                    metadata[slot] = decoded["metadata"]
                    if metadata[slot]["format"] == "DICOM" and pydicom is not None:
                        source_datasets[slot] = pydicom.dcmread(io.BytesIO(upload.getvalue()), force=True)
                except Exception as exc:
                    errors.append(f"{slot}: {exc}")
        if errors:
            for message in errors:
                st.error(message)

    st.write("")
    filled = len(images)
    top1, top2, top3 = st.columns(3)
    with top1: render_metric("VIEWS LOADED", f"{filled}/4", "Required four-view set")
    with top2: render_metric("IMAGE FORMAT", "Mixed" if len({m['format'] for m in metadata.values()}) > 1 else (next(iter(metadata.values()))["format"] if metadata else "—"), "Detected from uploaded files")
    with top3: render_metric("AI FINDINGS", "Unavailable", "No model configured")

    if images:
        st.markdown("#### Image review")
        grid = st.columns(4)
        for i, slot in enumerate(VIEW_SLOTS):
            with grid[i]:
                st.markdown(f'<div class="view-label">{slot}</div>', unsafe_allow_html=True)
                st.image(images[slot], use_container_width=True, clamp=True)
                m = metadata[slot]
                st.caption(f"{m['columns']} × {m['rows']} px · {m['format']}")
        st.markdown("#### Technical image checks")
        qa_rows = []
        for slot in VIEW_SLOTS:
            if slot not in metadata:
                qa_rows.append({"View": slot, "Status": "Missing", "Checks": "Upload required"})
            else:
                m = metadata[slot]
                flags = m["flags"]
                qa_rows.append({"View": slot, "Status": "Review flags" if flags else "Basic checks passed", "Checks": "; ".join(flags) if flags else "Pixel data decoded; no basic flags"})
        st.dataframe(pd.DataFrame(qa_rows), use_container_width=True, hide_index=True)
        st.caption("These are technical checks only. They do not establish mammogram quality or clinical suitability.")

        with st.expander("Limited image metadata (PHI fields are not displayed)"):
            safe_meta = []
            for slot, m in metadata.items():
                safe_meta.append({
                    "Assigned view": slot,
                    "Format": m["format"],
                    "Rows": m["rows"],
                    "Columns": m["columns"],
                    "DICOM laterality": m["dicom_laterality"],
                    "DICOM view position": m["dicom_view_position"],
                    "File fingerprint": m["file_hash"],
                })
            st.dataframe(pd.DataFrame(safe_meta), use_container_width=True, hide_index=True)

        st.markdown("#### Research-only DICOM SR export")
        if len(source_datasets) == 4 and set(source_datasets) == set(VIEW_SLOTS):
            try:
                from mammoassist.sr_writer import build_research_basic_text_sr
                sr_bytes = build_research_basic_text_sr(list(source_datasets.values()))
                st.download_button(
                    "Download research-only Basic Text SR",
                    data=sr_bytes,
                    file_name="mammoassist_research_only_sr.dcm",
                    mime="application/dicom",
                )
                st.caption("The SR contains research disclaimers and references to the four uploaded source instances. It contains no AI assessment and is not a clinically validated SR implementation.")
            except Exception as exc:
                st.warning(f"Research SR generation is unavailable: {exc}")
        else:
            st.caption("SR export is enabled only when all four uploaded views are DICOM files. All four must belong to the same study. This export is a test artifact, not a clinical report.")
        st.toggle("Show AI overlays", value=False, disabled=True, help="Disabled until a trained, independently evaluated localization model is configured.")

        st.markdown("#### Human review record")
        review_state = st.selectbox(
            "Research review status",
            ["Not reviewed", "Image set accepted for research review", "Needs image QA"],
            index=["Not reviewed", "Image set accepted for research review", "Needs image QA"].index(st.session_state.review_state),
        )
        review_note = st.text_area("Non-identifying research note", value=st.session_state.review_note, max_chars=500,
                                   placeholder="Example: verify view assignment before preprocessing.")
        if st.button("Save review event", type="primary", use_container_width=False):
            st.session_state.review_state = review_state
            st.session_state.review_note = review_note
            event_time = datetime.now(timezone.utc).isoformat(timespec="seconds")
            st.session_state.audit_log.append({
                "timestamp_utc": event_time,
                "case_id": case_id,
                "event": "research_review_saved",
                "status": review_state,
                "note": review_note,
                "views_loaded": sorted(images.keys()),
            })
            try:
                append_review_event(case_id, review_state, sorted(images.keys()), event_time)
            except Exception as exc:
                st.warning(f"Session log saved, but persistent audit write failed: {exc}")
            st.success("Research review event saved. Persistent audit stores a hashed case reference, status and view list only.")
    else:
        st.info("Load a synthetic demo case or upload images to start the four-view review.")

elif page == "Model & validation":
    st.markdown("### Model runtime and validation")
    runtime = ResearchOnnxRuntime()
    status = runtime.status()
    if status["ready"]:
        st.success(status["message"])
    else:
        st.warning(status["message"])
    s1, s2, s3 = st.columns(3)
    with s1: render_metric("MODEL", status.get("model_name") or "Not configured", status.get("model_version") or "No version loaded")
    with s2: render_metric("EXTERNAL VALIDATION", "Complete" if status.get("external_validation_completed") else "Pending", "Evidence required")
    with s3: render_metric("CALIBRATION", "Complete" if status.get("calibration_completed") else "Pending", "Not assumed from classifier scores")
    st.markdown("#### Included engineering components")
    st.markdown("- `mammoassist/models/multiview_fusion.py` — shared encoder, cross-view attention, density logits and per-view localization heatmap heads.  \n- `mammoassist/preprocessing.py` — DICOM/raster decoding, view-tag checks and fixed four-view tensor contract.  \n- `mammoassist/model_runtime.py` + `api/main.py` — ONNX runtime adapter and FastAPI endpoint.  \n- `model_manifest.template.json` — metadata and validation gate; no trained weights are included.")
    st.markdown('<div class="notice"><b>Model status:</b> the included PyTorch network is an untrained architecture scaffold. The API refuses inference until a trained ONNX file and a manifest with patient-level split verification are supplied. Any returned outputs remain raw research outputs, not probabilities or diagnoses.</div>', unsafe_allow_html=True)
    st.markdown("#### Reproducible data split and evaluation")
    st.code("""python tools/create_patient_split.py --manifest datasets/manifest.csv --output datasets/manifest_with_splits.csv
python tools/evaluate_model.py --predictions outputs/test_predictions.csv --output outputs/validation_report.json --threshold 0.5
python tools/build_model_card.py --metadata model_manifest.json --output MODEL_CARD.md""", language="bash")
    st.caption("The 0.5 threshold is only a descriptive example for research metrics; this app does not define a clinical cutoff. Evaluation must use held-out patients and a separately held external cohort.")
    with st.expander("Current model manifest"):
        manifest_path = Path(os.getenv("MAMMO_MODEL_MANIFEST", "model_manifest.json"))
        if manifest_path.exists():
            st.json(json.loads(manifest_path.read_text(encoding="utf-8")))
        else:
            st.info(f"No manifest file found at {manifest_path}.")

elif page == "PACS & OHIF":
    st.markdown("### Local PACS and OHIF integration")
    orthanc_url = os.getenv("ORTHANC_URL", "http://localhost:8042")
    ohif_url = os.getenv("OHIF_URL", "http://localhost:3000")
    st.markdown(f"**Orthanc URL:** `{orthanc_url}`  \n**DICOMweb root:** `{orthanc_url.rstrip('/')}/dicom-web/`  \n**OHIF viewer:** `{ohif_url}`  \n**FastAPI docs:** `{os.getenv('MAMMO_API_URL', 'http://localhost:8000')}/docs`")
    st.markdown('<div class="notice"><b>Local-development configuration:</b> the provided Docker Compose setup exposes services on localhost only and disables Orthanc authentication for convenience. Use only de-identified test data. Never expose this stack to a shared network or connect it to a hospital PACS without authentication, TLS, access controls, security review and institutional approval.</div>', unsafe_allow_html=True)
    if st.button("Test Orthanc connection", type="primary"):
        try:
            client = OrthancClient(base_url=orthanc_url)
            system_info = client.health()
            study_ids = client._request("GET", "/studies").json()
            st.success(f"Connected to Orthanc {system_info.get('Version', 'version unknown')}. Stored study count: {len(study_ids)}.")
            st.caption("Only the count and server version are shown; patient-level metadata is not displayed.")
        except Exception as exc:
            st.error(f"Orthanc connection failed: {exc}")
    st.markdown("#### Start the local integration stack")
    st.code("""docker compose up --build -d
docker compose ps""", language="bash")
    st.markdown("#### Service URLs")
    st.markdown("- [Streamlit dashboard](http://localhost:8501)  \n- [OHIF viewer](http://localhost:3000)  \n- [Orthanc UI](http://localhost:8042)  \n- [FastAPI OpenAPI docs](http://localhost:8000/docs)")
    st.caption("OHIF uses the Orthanc DICOMweb endpoint. CORS and unauthenticated access are configured only for local development. Verify compatibility with your chosen image archive and OHIF release before extending this configuration.")

else:  # Audit & integration
    st.markdown("### Audit trail and integration status")
    a, b = st.columns(2)
    with a:
        st.markdown('<div class="panel"><div class="panel-title">Integration components</div><div class="muted">Implemented as local-development scaffolds</div><br/>', unsafe_allow_html=True)
        st.markdown("**Orthanc REST client:** Implemented  \n**DICOMweb QIDO/WADO/STOW:** Orthanc plugin config included  \n**FastAPI inference service:** Implemented; model-gated  \n**ONNX Runtime:** Optional dependency; requires trained weights  \n**OHIF:** DICOMweb datasource config included  \n**DICOM SR:** Basic Text SR research writer included")
        st.markdown("</div>", unsafe_allow_html=True)
    with b:
        st.markdown('<div class="panel"><div class="panel-title">Validation checklist</div><div class="muted">Required before clinical study or deployment</div><br/>', unsafe_allow_html=True)
        st.markdown("- [ ] Confirm dataset licenses and permitted use  \n- [ ] Establish endpoint/ground-truth definition  \n- [ ] Split strictly at patient level  \n- [ ] Document preprocessing and exclusions  \n- [ ] Validate laterality/view mapping  \n- [ ] Report sensitivity, specificity, ROC-AUC and PR-AUC with confidence intervals  \n- [ ] Evaluate density/vendor subgroups and sample sizes  \n- [ ] Assess calibration separately  \n- [ ] Complete privacy, security, ethics and regulatory review")
        st.markdown("</div>", unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Persistent audit events")
    persistent_events = read_recent_events()
    if persistent_events:
        st.dataframe(pd.DataFrame(persistent_events), use_container_width=True, hide_index=True)
        st.download_button("Download persistent audit log (JSON)", data=json.dumps(persistent_events, indent=2),
                           file_name="mammoassist_persistent_audit.json", mime="application/json")
    else:
        st.info("No persistent review events have been recorded yet.")
    st.markdown("#### Current session audit events")
    if st.session_state.audit_log:
        audit_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        st.download_button("Download session audit log (JSON)", data=json.dumps(st.session_state.audit_log, indent=2),
                           file_name="mammoassist_session_audit.json", mime="application/json")
    else:
        st.caption("No review events in this current session.")

st.write("")
st.caption("MammoAssist Research Prototype v0.2.0 · Local demo only · No clinical interpretation · No patient data should be uploaded.")
