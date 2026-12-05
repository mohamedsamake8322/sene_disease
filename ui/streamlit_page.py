"""Main Sènè Disease page for plant and pest photo analysis."""

# WORKAROUND: Prevent Streamlit from inspecting torch.classes (compatibility issue)
import os
import sys
from pathlib import Path
import io
import base64
import binascii
import json
from typing import Dict, List, Any

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Apply PyTorch/Streamlit workaround
try:
    from utils.pytorch_fix import apply_pytorch_fix
    apply_pytorch_fix()
except ImportError:
    # Minimal fallback: simply neutralize __path__ if present
    try:
        import torch

        if hasattr(torch, "classes"):
            torch.classes.__path__ = []
    except (ImportError, AttributeError):
        pass

import streamlit as st
from PIL import Image
import datetime
import asyncio
import numpy as np
import requests

from utils.i18n import get_lang, language_selector, t
from utils.rear_camera import rear_camera_input
from utils.theme import apply_theme
from ui.tools_page import render_tools_section

try:
    from ecran import CULTURES_FR
except ImportError:
    CULTURES_FR = {}

try:
    from utils.blip2_explainer import generate_explanation_for_image, load_disease_info
except ImportError:
    generate_explanation_for_image = None
    load_disease_info = None

try:
    from utils.helpers import get_user_id
except ImportError:
    get_user_id = None

try:
    from services.database_service import DatabaseService
except ImportError:
    DatabaseService = None

API_BASE_URL = os.getenv("API_URL", "https://mohamedsamake8322-sene-disease-api.hf.space")
API_TIMEOUT = 30


def format_scientific(name: str | None, rank: str | None = None, italic: bool = True) -> str:
    """Markdown du nom scientifique : italique pour genre/espèce, normal pour famille/ordre/virus."""
    if not name or name == "—":
        return ""
    label = f"*{name}*" if italic else name
    if rank and rank != "espèce":
        label += f" · {rank}"
    return label


def get_api_url() -> str:
    return (
        st.session_state.get("api_base_url")
        or os.getenv("API_URL")
        or API_BASE_URL
    ).rstrip("/")


def call_hf_api(
    image_bytes: bytes,
    diagnostic_mode: str = "auto",
    crop: str = "",
    unknown_threshold: float = 0.55,
) -> Dict[str, Any]:
    api_url = get_api_url()
    try:
        files = {"file": ("image.jpg", image_bytes, "image/jpeg")}
        response = requests.post(
            f"{api_url}/predict",
            files=files,
            data={
                "mode": diagnostic_mode,
                "culture": crop,
                "unknown_threshold": str(unknown_threshold),
            },
            timeout=API_TIMEOUT,
        )
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        st.error(t("api_error", error=str(exc)))
        return {}


# Page configuration - MUST be the first Streamlit command
st.set_page_config(
    page_title=t("page_title"),
    page_icon="🌿",
    layout="wide",
)

apply_theme()

# Session state initialization
def init_session_state():
    defaults = {
        "uploaded_image": None,
        "image_bytes": None,
        "uploaded_image_path": None,
        "rear_camera_value": None,
        "camera_widget_version": 0,
        "lang": "fr",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# Folder for light images for visual confirmation
DATASET_LIGHT_ROOT = Path("dataset_light")


def _map_to_dataset_light(original_path: str) -> str:
    """
    Tries to remap an image path from the full dataset to dataset_light.
    Keeps the same relative structure from 'dataset_final' if possible.
    """
    try:
        p = Path(original_path)
        parts = p.parts
        if "dataset_final" in parts:
            idx = parts.index("dataset_final")
            rel = Path(*parts[idx + 1 :]) if idx + 1 < len(parts) else Path(".")
            candidate = DATASET_LIGHT_ROOT / rel
            if candidate.exists():
                return str(candidate)
    except Exception:
        pass
    # Fallback: keep the original path if nothing found in dataset_light
    return original_path


def _get_light_images_for_disease(disease_name: str, max_images: int = 4) -> list[str]:
    """
    Retrieves up to max_images images in dataset_light for a given disease.
    Tries several folder name variants for robustness
    (spaces vs underscores).
    """
    candidates = [
        disease_name,
        disease_name.replace(" ", "_"),
        disease_name.replace(" ", ""),
    ]

    for name in candidates:
        disease_dir = DATASET_LIGHT_ROOT / name
        if disease_dir.exists() and disease_dir.is_dir():
            imgs = []
            for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
                imgs.extend(sorted(str(p) for p in disease_dir.glob(ext)))
            if imgs:
                return imgs[:max_images]

    return []


def _get_available_crops() -> list[str]:
    classes_info_path = project_root / "classes_info.json"
    if not classes_info_path.is_file():
        return []
    try:
        with classes_info_path.open(encoding="utf-8") as file:
            classes_info = json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        st.sidebar.warning(t("crop_list_error", error=str(exc)))
        return []
    if not isinstance(classes_info, dict):
        st.sidebar.warning(t("crop_metadata_invalid"))
        return []
    return sorted(
        {
            class_name.split("__", 1)[0]
            for class_name in classes_info
            if "__" in class_name and not class_name.startswith("ravageur__")
        }
    )


def _is_plant_like(image: Image.Image, green_threshold: float = 0.18) -> bool:
    """
    Simple heuristic to filter images that are obviously not crop leaves
    (based on green channel dominance).
    This is not a classifier, just a UX safeguard.
    """
    try:
        arr = np.array(image.convert("RGB")).astype("float32") / 255.0
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        green_dominance = (g > r) & (g > b)
        ratio_green = float(green_dominance.mean())
        return ratio_green >= green_threshold
    except Exception:
        return True  # in case of doubt, let the AI decide


def save_analyzed_image(
    image: Image.Image,
    disease_name: str,
    confidence: float | None = None,
    disease_data: dict | None = None,
    original_bytes: bytes | None = None,
    original_filename: str | None = None,
):
    """
    Saves the analyzed image to a folder named after the detected disease.
    Also saves metadata to local SQLite database.
    
    Creates folder structure: prediction_logs/<disease_name>/
    Returns the path where the image was saved.
    """
    try:
        # Create base prediction logs directory
        base_dir = project_root / "prediction_logs"
        base_dir.mkdir(exist_ok=True)
        
        # Sanitize disease name for folder creation
        safe_disease_name = disease_name.replace(" ", "_").replace("/", "_")
        disease_dir = base_dir / safe_disease_name
        disease_dir.mkdir(exist_ok=True)
        
        # Generate filename with timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        extension = Path(original_filename or "").suffix.lower()
        if extension not in {".jpg", ".jpeg", ".png", ".webp"}:
            extension = ".jpg"
        image_filename = f"{timestamp}_analysis{extension}"
        image_path = disease_dir / image_filename
        
        if original_bytes:
            image_path.write_bytes(original_bytes)
        else:
            image.save(str(image_path), quality=95)
        
        # Save metadata as JSON
        metadata = {
            "timestamp": datetime.datetime.now().isoformat(),
            "disease": disease_name,
            "confidence": float(confidence) if confidence is not None else None,
            "image_file": image_filename,
            "scientific_name": (disease_data or {}).get("scientific_name") if (disease_data or {}).get("scientific_name") not in (None, "—") else None,
            "taxon_rank": (disease_data or {}).get("taxon_rank") or None,
            "scientific_italic": (disease_data or {}).get("scientific_italic", True),
        }
        metadata_filename = f"{timestamp}_metadata.json"
        metadata_path = disease_dir / metadata_filename
        
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        if DatabaseService is not None and get_user_id is not None:
            try:
                db_service = DatabaseService()
                asyncio.run(db_service.save_analysis(
                    user_id=get_user_id(),
                    disease_name=disease_name,
                    confidence=confidence,
                    image_path_log=str(image_path),
                    disease_data=disease_data
                ))
            except Exception as db_err:
                st.warning(t("save_database_error", error=str(db_err)))
        
        return str(image_path)
    
    except Exception as e:
        st.warning(t("save_image_error", error=str(e)))
        return None


# --------------------------
# Simple internationalization
# --------------------------

# Titre
st.title(t("page_title"))
st.markdown(t("page_subtitle"))

def diagnose_image(
    image: Image.Image,
    uploaded_image_path: str | None = None,
    k: int = 5,
    unknown_threshold: float = 0.55,
    diagnostic_mode: str = "auto",
    crop: str = "",
):
    """
    Call the Hugging Face API for disease prediction.
    Compatible avec le nouveau format de réponse SmartAgri v2.0 :
      diagnostic, confidence, confidence_pct, is_uncertain,
      quality, quality_score, reliability, crop, scientific_name,
      category, top3, conseil
    """
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=95)
    image_bytes = buffer.getvalue()

    result = call_hf_api(image_bytes, diagnostic_mode, crop, unknown_threshold)
    if not result:
        return {
            "predicted_disease":    "UNKNOWN DISEASE",
            "predicted_similarity": None,
            "is_unknown":           True,
            "neighbors":            [],
            "confidence_pct":       "—",
            "quality":              "—",
            "reliability":          "—",
            "crop":                 "—",
            "scientific_name":      "—",
            "taxon_rank":           "",
            "scientific_italic":    True,
            "category":             "—",
            "conseil":              "",
            "top3":                 [],
        }

    # Nouveau format : top3 remplace topk_neighbors
    top3 = result.get("top3", [])
    neighbors = [
        {
            "rank":       t.get("rank", i + 1),
            "disease":    t.get("display_name", t.get("disease", "Unknown")),
            "similarity": t.get("confidence", 0.0),
            "image_path": None,
        }
        for i, t in enumerate(top3)
    ]

    # Nom de la maladie : nouveau champ "diagnostic"
    pred_disease = (
        result.get("diagnostic")
        or result.get("predicted_disease")
        or "UNKNOWN DISEASE"
    )
    # Nettoie les emojis/préfixes du diagnostic
    if pred_disease.startswith("🌿 "):
        pred_disease = pred_disease[2:].strip()
    if pred_disease.startswith("⚠️"):
        pred_disease = pred_disease.replace("⚠️", "").strip()

    # Confiance : nouveau champ "confidence"
    confidence_value = result.get("confidence")
    if confidence_value is None:
        confidence_value = result.get("predicted_score")
    confidence = float(confidence_value) if confidence_value is not None else 0.0

    # Incertitude : nouveau champ "is_uncertain"
    is_unknown = bool(result.get("is_uncertain", result.get("is_unknown", True)))
    is_unknown = is_unknown or confidence < unknown_threshold

    return {
        "predicted_disease":    pred_disease,
        "predicted_similarity": confidence,
        "is_unknown":           is_unknown,
        "neighbors":            neighbors,
        "confidence_pct":       result.get("confidence_pct", f"{confidence*100:.1f}%" if confidence else "—"),
        "quality":              result.get("quality", "—"),
        "reliability":          result.get("reliability", "—"),
        "crop":                 result.get("crop", "—"),
        "scientific_name":      result.get("scientific_name") or "—",
        "taxon_rank":           result.get("taxon_rank") or "",
        "scientific_italic":    result.get("scientific_italic", True) is not False,
        "category":             result.get("category", "—"),
        "conseil":              result.get("conseil", ""),
        "top3":                 top3,
    }


def _is_confident_unknown(result, faiss_threshold: float = 0.55, min_agreement: int = 3):
    """
    Double logic pro for 'unknown disease':
    - threshold on prototype similarity
    - coherence of HF neighbor responses
    """
    is_unknown_flag = result.get("is_unknown", False)
    neighbors = result.get("neighbors", [])

    if not neighbors:
        return bool(is_unknown_flag)

    top = neighbors[:min_agreement]
    diseases = [n["disease"] for n in top if n.get("disease")]
    if not diseases:
        return bool(is_unknown_flag)
    main = diseases[0]
    same_count = sum(1 for d in diseases if d == main)

    return bool(is_unknown_flag) and same_count < min_agreement

# Sidebar
st.sidebar.title(t("detection"))
language_selector(container="sidebar")
st.sidebar.markdown(t("sidebar_instructions"))
st.session_state["api_base_url"] = (
    os.getenv("API_URL") or API_BASE_URL
).strip().rstrip("/")

# Capture/upload area stays out of the way while the selected photo is being reviewed.
if st.session_state.get("uploaded_image") is None:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader(t("take_photo"))
        camera_data = rear_camera_input(
            value=st.session_state.get("rear_camera_value"),
            version=st.session_state.camera_widget_version,
            key=f"sene_rear_camera_{st.session_state.camera_widget_version}",
            button_label=t("camera_rear_button"),
            help_text=t("camera_rear_help"),
            retake_label=t("camera_retake_button"),
            size_error=t("camera_size_error"),
            read_error=t("camera_read_error"),
            preview_alt=t("camera_preview_alt"),
        )

        if camera_data:
            try:
                media_type, encoded_image = camera_data.split(",", maxsplit=1)
                if not media_type.lower().startswith("data:image/"):
                    raise ValueError(t("camera_invalid_image"))
                image_type = media_type[5:].split(";", maxsplit=1)[0].lower()
                extension = {
                    "image/jpeg": ".jpg",
                    "image/png": ".png",
                    "image/webp": ".webp",
                }.get(image_type)
                if extension is None:
                    raise ValueError(t("camera_unsupported_format"))
                image_bytes = base64.b64decode(encoded_image, validate=True)
                if len(image_bytes) == 0:
                    st.error(t("capture_empty"))
                else:
                    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    st.session_state.rear_camera_value = camera_data
                    st.session_state.uploaded_image = image
                    st.session_state.image_bytes = image_bytes
                    st.session_state.uploaded_image_path = f"capture{extension}"
            except (ValueError, binascii.Error) as e:
                st.error(t("capture_error", error=str(e)))
            except Exception as e:
                st.error(t("capture_error", error=str(e)))

    with col2:
        st.subheader(t("upload_image"))
        uploaded_file = st.file_uploader(
            t("choose_image"),
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
            key=f"photo_upload_{st.session_state.camera_widget_version}",
        )

        if uploaded_file:
            try:
                uploaded_file.seek(0)
                image_bytes = uploaded_file.read()
                if not isinstance(image_bytes, bytes):
                    image_bytes = bytes(image_bytes)
                if len(image_bytes) == 0:
                    st.error(t("upload_empty"))
                else:
                    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                    st.session_state.uploaded_image = image
                    st.session_state.image_bytes = image_bytes
                    st.session_state.uploaded_image_path = uploaded_file.name
                    uploaded_file.seek(0)
            except Exception as e:
                st.error(t("upload_error", error=str(e)))

if st.session_state.get("uploaded_image") is None:
    render_tools_section()

# Display the selected image and confirm before starting inference.
if (
    st.session_state.get("uploaded_image") is not None
    and not st.session_state.get("show_results", False)
):
    st.markdown(
        """
        <style>
        @media (max-width: 768px) {
            [data-testid="stHeader"], [data-testid="stSidebar"] { display: none; }
            [data-testid="stAppViewContainer"] .block-container {
                max-width: 100%; padding: 0 !important;
            }
            .st-key-photo_review {
                position: fixed; z-index: 999; inset: 0; width: 100vw;
                height: 100vh; height: 100dvh; overflow-y: auto;
                padding: max(12px, env(safe-area-inset-top)) 14px
                         max(14px, env(safe-area-inset-bottom));
                background: #101510; color: #fff;
            }
            .st-key-photo_review h1, .st-key-photo_review h2, .st-key-photo_review h3,
            .st-key-photo_review label,
            .st-key-photo_review [data-testid="stWidgetLabel"],
            .st-key-photo_review [data-testid="stExpander"] {
                color: #fff !important;
            }
            .st-key-photo_review [data-testid="stImage"] img {
                width: 100%; max-height: 54dvh; object-fit: contain;
                border-radius: 12px; background: #050805;
            }
            .st-key-photo_actions {
                position: sticky; bottom: -14px; z-index: 2;
                padding: 10px 0 max(10px, env(safe-area-inset-bottom));
                background: linear-gradient(transparent, #101510 22%);
            }
            .st-key-photo_actions button[kind="secondary"]
            [data-testid="stMarkdownContainer"] p {
                color: #203227 !important;
            }
            .st-key-photo_actions button[kind="primary"]
            [data-testid="stMarkdownContainer"] p,
            .st-key-photo_review [data-testid="stExpander"] p {
                color: #fff !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="photo_review"):
        st.subheader(t("photo_review_label"))
        if st.session_state.get("image_bytes"):
            st.image(st.session_state.image_bytes)
        else:
            st.image(st.session_state.uploaded_image)

        with st.expander(t("advanced_options")):
            mode_labels = {
                "auto": t("mode_auto"),
                "disease": t("mode_disease"),
                "insect": t("mode_insect"),
                "all": t("mode_all"),
            }
            selected_mode = st.radio(
                t("mode_heading"),
                list(mode_labels),
                format_func=mode_labels.get,
                horizontal=True,
                key="diagnostic_mode",
            )
            crop_options = [""] + _get_available_crops()
            if len(crop_options) == 1:
                st.info(t("crop_metadata_missing"))
            selected_crop = st.selectbox(
                t("crop_label"),
                crop_options,
                format_func=lambda crop_name: (
                    t("unknown_crop")
                    if not crop_name
                    else (
                        CULTURES_FR.get(crop_name, crop_name.replace("_", " ").capitalize())
                        if get_lang() == "fr"
                        else crop_name.replace("_", " ").capitalize()
                    )
                ),
                key="diagnostic_crop",
            )
            st.info(t("mode_pending"))

        with st.container(key="photo_actions"):
            analyze_column, change_column = st.columns([1.5, 1])
            analyze_clicked = analyze_column.button(
                t("analyze_button"),
                type="primary",
                use_container_width=True,
            )
            change_clicked = change_column.button(
                t("change_photo"),
                use_container_width=True,
            )

        if change_clicked:
            for key in [
                "uploaded_image",
                "image_bytes",
                "uploaded_image_path",
                "rear_camera_value",
            ]:
                st.session_state.pop(key, None)
            st.session_state.camera_widget_version += 1
            st.rerun()

        if analyze_clicked:
            with st.spinner(t("analysis_spinner")):
                try:
                    image = Image.open(io.BytesIO(st.session_state.image_bytes)).convert("RGB")

                    if selected_mode == "disease" and not _is_plant_like(image):
                        st.error(t("not_leaf_message"))
                        st.session_state.show_results = False
                    else:
                        diagnosis = diagnose_image(
                            image,
                            uploaded_image_path=st.session_state.get("uploaded_image_path"),
                            k=5,
                            unknown_threshold=0.55,
                            diagnostic_mode=selected_mode,
                            crop=selected_crop,
                        )
                        diagnosis["requested_mode"] = selected_mode
                        diagnosis["selected_crop"] = selected_crop

                        st.session_state.detection_result = diagnosis
                        st.session_state.image_for_explanation = image
                        st.session_state.show_results = True

                        pred_disease = diagnosis.get("predicted_disease", "Unknown")
                        if diagnosis.get("is_unknown", False) or not pred_disease:
                            pred_disease = "UNKNOWN DISEASE"
                        confidence = diagnosis.get("predicted_similarity") or diagnosis.get("confidence")
                        save_analyzed_image(
                            image,
                            pred_disease,
                            confidence,
                            diagnosis,
                            original_bytes=st.session_state.get("image_bytes"),
                            original_filename=st.session_state.get("uploaded_image_path"),
                        )
                except Exception as e:
                    st.error(t("analysis_error", error=str(e)))
                    st.session_state.show_results = False

            if st.session_state.get("show_results", False):
                st.rerun()

# Display results – Plantix mode (name + similar images)
if st.session_state.get("show_results", False) and "detection_result" in st.session_state:
    diagnosis = st.session_state.detection_result

    st.markdown("---")
    st.subheader(t("diagnosis_heading"))
    st.success(t("analysis_done"))

    pred_disease   = diagnosis.get("predicted_disease")
    is_unknown     = diagnosis.get("is_unknown", False)
    neighbors      = diagnosis.get("neighbors", [])
    confidence     = diagnosis.get("predicted_similarity")
    confidence_pct = diagnosis.get("confidence_pct", f"{confidence*100:.1f}%" if confidence else "—")
    quality        = diagnosis.get("quality", "—") if not is_unknown else "—"
    reliability    = diagnosis.get("reliability", "—") if not is_unknown else "—"
    crop           = diagnosis.get("crop", "—") if not is_unknown else "—"
    sci_name       = diagnosis.get("scientific_name", "—") if not is_unknown else "—"
    category       = diagnosis.get("category", "—") if not is_unknown else "—"
    conseil        = diagnosis.get("conseil", "") if not is_unknown else ""

    st.subheader(t("probable_disease"))

    if is_unknown or not pred_disease or pred_disease == "UNKNOWN DISEASE":
        st.warning(f"{t('uncertain_result')} — {t('unknown_disease')}")
        st.caption(t("unknown_guidance"))
    else:
        if sci_name and sci_name != "—":
            # Nom scientifique en titre, nom courant dessous (moins ambigu que « aphids », etc.)
            st.markdown(f"## 🌿 {format_scientific(sci_name, diagnosis.get('taxon_rank'), diagnosis.get('scientific_italic', True))}")
            if pred_disease and pred_disease.lower() != sci_name.lower():
                st.markdown(f"##### {pred_disease}")
        else:
            st.markdown(f"## 🌿 {pred_disease}")

    # ── Métriques Niveau 5 ──
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(t("confidence"), confidence_pct)
    m2.metric(t("quality"), quality)
    m3.metric(t("reliability"), reliability)
    m4.metric(t("category"), category)

    # ── Détails scientifiques ──
    if crop and crop != "—":
        st.caption(f"🌾 {crop}")
    st.caption(
        f"{t('mode_heading')} {t('mode_' + diagnosis.get('requested_mode', 'auto'))}"
    )
    if diagnosis.get("selected_crop"):
        st.caption(
            f"{t('crop_label')}: "
            f"{diagnosis['selected_crop'].replace('_', ' ').capitalize()}"
        )

    # ── Conseil agronomique ──
    if conseil:
        st.info(conseil)

    # Load the base knowledge from JSON (deterministic source of truth)
    if not is_unknown and pred_disease and pred_disease != "UNKNOWN DISEASE" and load_disease_info:
        disease_data = load_disease_info(
            pred_disease,
            allow_fuzzy=False,
            language_code=get_lang(),
        )
    else:
        disease_data = {
            "disease": pred_disease or "Unknown Disease",
            "symptoms": [],
            "cause": "",
            "management": [],
        }
        if not is_unknown and pred_disease and load_disease_info is None:
            st.info(t("disease_info_unavailable"))

    # Show comparison photos before the descriptive information.
    if not is_unknown and pred_disease:
        st.markdown("---")
        st.markdown(t("visual_confirmation"))
        light_images = _get_light_images_for_disease(pred_disease, max_images=4)
        if light_images:
            cols = st.columns(2)
            for idx, img_path in enumerate(light_images):
                with cols[idx % len(cols)]:
                    try:
                        ref_img = Image.open(img_path).convert("RGB")
                        st.image(ref_img)
                    except Exception:
                        st.warning(t("reference_image_unavailable"))
        else:
            st.caption(t("visual_confirmation_pending"))

    # ====== STEP 1: Show basic information ======
    st.markdown(f"### {t('descriptive_sheet')}")
    if disease_data.get("description"):
        st.markdown(f"### {t('description')}")
        st.write(disease_data["description"])

    # Scientific name & pathogen type
    col1, col2 = st.columns(2)
    with col1:
        if disease_data.get("scientific_name"):
            st.markdown(f"**{t('scientific_name')}:** {disease_data['scientific_name']}")
    with col2:
        if disease_data.get("pathogen_type"):
            st.markdown(f"**{t('pathogen_type')}:** {disease_data['pathogen_type']}")

    # Hosts
    if disease_data.get("hosts"):
        st.markdown(f"### {t('hosts')}")
        for host in disease_data["hosts"]:
            st.markdown(f"- {host}")

    # Susceptibility
    if disease_data.get("susceptibility"):
        st.markdown(f"### {t('susceptibility')}")
        suscept = disease_data["susceptibility"]
        
        if suscept.get("highly_susceptible"):
            st.markdown(f"**{t('highly_susceptible')}**")
            for item in suscept["highly_susceptible"]:
                st.markdown(f"- {item}")
        
        if suscept.get("moderately_susceptible"):
            st.markdown(f"**{t('moderately_susceptible')}**")
            for item in suscept["moderately_susceptible"]:
                st.markdown(f"- {item}")
        
        if suscept.get("more_tolerant"):
            st.markdown(f"**{t('more_tolerant')}**")
            for item in suscept["more_tolerant"]:
                st.markdown(f"- {item}")

    # ====== BUTTON to expand for more details ======
    if st.button(t("detailed_info_button"), type="secondary", use_container_width=True):
        st.session_state.show_detailed_info = True

    # ====== STEP 2: Show detailed information (after button click) ======
    if st.session_state.get("show_detailed_info", False):
        st.markdown("---")
        st.markdown(f"### {t('detailed_info')}")

        # Symptoms and damage
        if disease_data.get("symptoms"):
            st.markdown(f"**{t('symptoms_and_damage')}**")
            for item in disease_data["symptoms"]:
                st.markdown(f"- {item}")

        # Disease cycle and spread
        if disease_data.get("disease_cycle_and_spread"):
            st.markdown(f"**{t('disease_cycle')}**")
            for item in disease_data["disease_cycle_and_spread"]:
                st.markdown(f"- {item}")

        # Favorable conditions
        if disease_data.get("favorable_conditions"):
            st.markdown(f"**{t('favorable_conditions')}**")
            for item in disease_data["favorable_conditions"]:
                st.markdown(f"- {item}")

        # Pathogen characteristics
        if disease_data.get("pathogen_characteristics"):
            st.markdown(f"**{t('pathogen_characteristics')}**")
            for item in disease_data["pathogen_characteristics"]:
                st.markdown(f"- {item}")

        # Monitoring
        if disease_data.get("monitoring"):
            st.markdown(f"**{t('monitoring')}**")
            for item in disease_data["monitoring"]:
                st.markdown(f"- {item}")

        # Management
        if disease_data.get("management"):
            st.markdown(f"**{t('management')}**")
            for item in disease_data["management"]:
                st.markdown(f"- {item}")

        # Prevention (if available)
        if disease_data.get("prevention"):
            st.markdown(f"**{t('prevention')}**")
            for item in disease_data["prevention"]:
                st.markdown(f"- {item}")

        source_file = disease_data.get("_source_file")
        if source_file:
            st.caption(f"🔗 {t('source', source=source_file)}")

    # Optional: generate an AI explanation for the predicted disease.
    if (
        not is_unknown
        and pred_disease
        and "image_for_explanation" in st.session_state
        and generate_explanation_for_image
    ):
        if st.checkbox(t("ai_explanation"), value=False):
            with st.spinner(t("ai_explanation_spinner")):
                try:
                    explanation = generate_explanation_for_image(
                        st.session_state.image_for_explanation,
                        pred_disease,
                        language_code=get_lang(),
                    )
                    st.markdown(t("ai_explanation_heading"))
                    st.write(explanation)
                except Exception as e:
                    st.error(t("ai_explanation_error", error=str(e)))

    # Button for new detection
    if st.button(t("new_detection"), use_container_width=True):
        for key in [
            "uploaded_image",
            "image_bytes",
            "uploaded_image_path",
            "image_for_explanation",
            "detection_result",
            "show_results",
            "show_detailed_info",
            "rear_camera_value",
        ]:
            if key in st.session_state:
                del st.session_state[key]
        st.session_state.camera_widget_version += 1
        st.rerun()

