"""Reusable dashboard for the agricultural tools section."""

import json
from pathlib import Path

import streamlit as st

from utils.i18n import get_lang, t

PROJECT_ROOT = Path(__file__).resolve().parents[1]

try:
    from ecran import CULTURES_FR
except ImportError:
    CULTURES_FR = {}


def available_crops() -> list[str]:
    metadata_path = PROJECT_ROOT / "classes_info.json"
    if not metadata_path.is_file():
        return []
    try:
        with metadata_path.open(encoding="utf-8") as file:
            class_metadata = json.load(file)
    except (OSError, json.JSONDecodeError) as error:
        st.warning(t("crop_list_error", error=str(error)))
        return []
    if not isinstance(class_metadata, dict):
        st.warning(t("crop_metadata_invalid"))
        return []
    return sorted(
        {
            class_name.split("__", 1)[0]
            for class_name in class_metadata
            if isinstance(class_name, str)
            and "__" in class_name
            and not class_name.startswith("ravageur__")
        }
    )


def crop_label(crop: str) -> str:
    if get_lang() == "fr":
        return CULTURES_FR.get(crop, crop.replace("_", " ").capitalize())
    return crop.replace("_", " ").capitalize()


def _render_crop_library(crops: list[str]) -> None:
    query = st.text_input(t("tools_library_search"), key="tools_crop_search").strip().casefold()
    matching_crops = [crop for crop in crops if query in crop_label(crop).casefold()]
    if not crops:
        st.warning(t("crop_metadata_missing"))
    if not matching_crops:
        st.caption(t("tools_library_empty"))
        return
    columns = st.columns(3)
    for index, crop in enumerate(matching_crops):
        with columns[index % len(columns)]:
            st.markdown(f"🌿 **{crop_label(crop)}**")
            st.caption(t("tools_library_pending"))


def _render_fertilizer_calculator(crops: list[str]) -> None:
    st.info(t("tools_fertilizer_note"))
    st.selectbox(
        t("tools_crop"),
        crops,
        format_func=crop_label,
        index=None,
        placeholder=t("tools_select_crop"),
        key="tools_fertilizer_crop",
    )
    st.number_input(
        t("tools_area"),
        min_value=0.0,
        step=0.1,
        format="%.2f",
        key="tools_fertilizer_area",
    )
    st.selectbox(
        t("tools_stage"),
        [
            t("tools_stage_seedling"),
            t("tools_stage_growth"),
            t("tools_stage_flowering"),
            t("tools_stage_fruiting"),
        ],
        key="tools_fertilizer_stage",
    )
    st.text_input(t("tools_fertilizer_product"), key="tools_fertilizer_name")
    st.button(t("tools_calculation_unavailable"), disabled=True)
    st.warning(t("tools_no_calculation"))


def _render_pesticide_calculator(crops: list[str]) -> None:
    st.info(t("tools_input_note"))
    st.selectbox(
        t("tools_crop"),
        crops,
        format_func=crop_label,
        index=None,
        placeholder=t("tools_select_crop"),
        key="tools_pesticide_crop",
    )
    st.selectbox(
        t("tools_product_kind"),
        [
            t("tools_kind_fertilizer"),
            t("tools_kind_protection"),
            t("tools_kind_adjuvant"),
            t("tools_kind_other"),
        ],
        index=1,
        key="tools_pesticide_kind",
    )
    st.text_input(t("tools_active_ingredient"), key="tools_active_ingredient_value")
    st.number_input(
        t("tools_water"),
        min_value=0.0,
        step=0.5,
        format="%.1f",
        key="tools_water_volume",
    )
    st.selectbox(
        t("tools_sprayer"),
        [
            t("tools_sprayer_manual"),
            t("tools_sprayer_motorized"),
            t("tools_sprayer_boom"),
            t("tools_sprayer_other"),
        ],
        key="tools_sprayer_type",
    )
    tank_options = [
        t("tools_tank_15"),
        t("tools_tank_16"),
        t("tools_tank_20"),
        t("tools_tank_25"),
        t("tools_other"),
    ]
    tank_choice = st.selectbox(
        t("tools_tank"),
        tank_options,
        key="tools_tank_capacity",
    )
    if tank_choice == t("tools_other"):
        st.number_input(
            t("tools_custom_tank"),
            min_value=0.0,
            step=0.5,
            format="%.1f",
            key="tools_tank_custom",
        )
    st.number_input(
        t("tools_area"),
        min_value=0.0,
        step=0.1,
        format="%.2f",
        key="tools_pesticide_area",
    )
    st.button(t("tools_calculation_unavailable"), disabled=True)
    st.warning(t("tools_no_recommendation"))


def render_tools_section() -> None:
    st.markdown(
        """
        <style>
        .st-key-tools_calculator_tiles [data-testid="stButton"] > button {
            min-height: 138px; padding: 14px; border: 1.5px solid #c5cecf;
            border-radius: 18px; background: #fff; color: #10264d;
            font-size: 1rem; font-weight: 650; text-align: left;
            white-space: pre-line;
        }
        .st-key-tools_library_tiles [data-testid="stButton"] > button {
            min-height: 112px; padding: 14px; border: 0;
            border-radius: 18px; background: #dfe5ff; color: #10264d;
            font-size: 1rem; font-weight: 650; text-align: left;
            white-space: pre-line;
        }
        .st-key-tools_calculator_tiles [data-testid="stButton"] > button:hover,
        .st-key-tools_library_tiles [data-testid="stButton"] > button:hover {
            border-color: #6677cb; box-shadow: 0 5px 16px rgba(24, 48, 96, .12);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    crops = available_crops()
    with st.container(key="tools_dashboard"):
        st.subheader(t("tools_dashboard_title"))
        calculator_tools = [
            ("fertilizer", "🌱", "tools_tile_fertilizer"),
            ("pesticide", "🧴", "tools_tile_pesticide"),
            ("farming", "🧮", "tools_tile_farming"),
        ]
        with st.container(key="tools_calculator_tiles"):
            columns = st.columns(3)
            for index, (tool_id, icon, label_key) in enumerate(calculator_tools):
                if columns[index].button(
                    f"{icon}\n\n{t(label_key)}",
                    key=f"tools_tile_{tool_id}",
                    use_container_width=True,
                ):
                    st.session_state["selected_agricultural_tool"] = tool_id

        st.subheader(t("tools_library_heading"))
        library_tools = [
            ("crops", "🌿", "tools_library_crops"),
            ("pests", "🐛", "tools_library_pests"),
            ("tips", "🌱", "tools_library_tips"),
            ("alerts", "⚠️", "tools_library_alerts"),
        ]
        with st.container(key="tools_library_tiles"):
            for row_start in range(0, len(library_tools), 2):
                columns = st.columns(2)
                for index, (tool_id, icon, label_key) in enumerate(
                    library_tools[row_start : row_start + 2]
                ):
                    if columns[index].button(
                        f"{t(label_key)}\n\n{icon}",
                        key=f"tools_tile_{tool_id}",
                        use_container_width=True,
                    ):
                        st.session_state["selected_agricultural_tool"] = tool_id

    selected_tool = st.session_state.get("selected_agricultural_tool")
    if not selected_tool:
        return

    st.divider()
    title_keys = {
        "fertilizer": "tools_tile_fertilizer",
        "pesticide": "tools_tile_pesticide",
        "farming": "tools_tile_farming",
        "crops": "tools_library_crops",
        "pests": "tools_library_pests",
        "tips": "tools_library_tips",
        "alerts": "tools_library_alerts",
    }
    title_column, back_column = st.columns([3, 1])
    title_column.subheader(t(title_keys[selected_tool]))
    if back_column.button(t("tools_back"), key="tools_back_to_cards"):
        st.session_state.pop("selected_agricultural_tool", None)
        return

    if selected_tool == "fertilizer":
        _render_fertilizer_calculator(crops)
    elif selected_tool == "pesticide":
        _render_pesticide_calculator(crops)
    elif selected_tool == "crops":
        st.info(t("tools_library_note"))
        _render_crop_library(crops)
    else:
        note_keys = {
            "farming": "tools_farming_pending",
            "pests": "tools_pests_pending",
            "tips": "tools_tips_pending",
            "alerts": "tools_alerts_pending",
        }
        st.info(t(note_keys[selected_tool]))
