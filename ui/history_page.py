"""Gallery of photos saved after a successful diagnosis."""

import json
from pathlib import Path
from typing import Any, Dict, List

import streamlit as st

from utils.i18n import get_lang, language_selector
from utils.theme import apply_theme


st.set_page_config(page_title="Sènè Disease — Historique", page_icon="🖼️", layout="wide")
apply_theme()
language_selector(container="sidebar")
is_french = get_lang() == "fr"
project_root = Path(__file__).resolve().parents[1]
history_root = project_root / "prediction_logs"

title = "🖼️ Historique des photos" if is_french else "🖼️ Photo history"
st.markdown(f'<div class="page-hero"><h1>{title}</h1></div>', unsafe_allow_html=True)
st.caption(
    "Les images originales sont conservées sans redimensionnement. "
    "Sur l’hébergement Streamlit, les fichiers locaux peuvent être éphémères."
    if is_french
    else "Original images are kept without resizing. Files stored locally on Streamlit hosting may be temporary."
)


def _read_entries() -> List[Dict[str, Any]]:
    entries = []
    if not history_root.exists():
        return entries

    for image_path in history_root.rglob("*_analysis.*"):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            continue
        try:
            modified = image_path.stat().st_mtime
        except OSError:
            continue
        prefix = image_path.stem.removesuffix("_analysis")
        metadata_path = image_path.with_name(f"{prefix}_metadata.json")
        metadata: Dict[str, Any] = {}
        if metadata_path.is_file():
            try:
                with metadata_path.open(encoding="utf-8") as file:
                    loaded = json.load(file)
                if isinstance(loaded, dict):
                    metadata = loaded
            except (OSError, json.JSONDecodeError):
                metadata = {}
        entries.append(
            {
                "path": image_path,
                "disease": metadata.get("disease", image_path.parent.name),
                "scientific_name": metadata.get("scientific_name"),
                "taxon_rank": metadata.get("taxon_rank"),
                "scientific_italic": metadata.get("scientific_italic", True) is not False,
                "timestamp": metadata.get("timestamp", ""),
                "modified": modified,
            }
        )
    return sorted(entries, key=lambda entry: entry["modified"], reverse=True)


entries = _read_entries()
if not entries:
    st.info(
        "Aucune photo enregistrée pour le moment. Une image sera ajoutée ici après son analyse."
        if is_french
        else "No photos saved yet. An image will appear here after it is analyzed."
    )
else:
    for start in range(0, len(entries), 2):
        columns = st.columns(2)
        for column, entry in zip(columns, entries[start : start + 2]):
            with column:
                with st.container(border=True):
                    st.image(str(entry["path"]))
                    sci = entry.get("scientific_name")
                    if sci:
                        label = f"*{sci}*" if entry["scientific_italic"] else sci
                        if entry.get("taxon_rank") and entry["taxon_rank"] != "espèce":
                            label += f" · {entry['taxon_rank']}"
                        st.markdown(f"**{label}**")
                        if entry["disease"].replace("_", " ").lower() != sci.lower():
                            st.caption(entry["disease"].replace("_", " "))
                    else:
                        st.markdown(f"**{entry['disease']}**")
                    st.caption(entry["timestamp"] or entry["path"].name)
