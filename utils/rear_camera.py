"""Mobile camera component that requests the environment-facing camera."""

from pathlib import Path
from typing import Optional

import streamlit.components.v1 as components


_rear_camera = components.declare_component(
    "sene_disease_rear_camera",
    path=str(Path(__file__).resolve().parents[1] / "ui" / "components" / "rear_camera"),
)


def rear_camera_input(
    *,
    value: Optional[str],
    key: str,
    button_label: str,
    help_text: str,
) -> Optional[str]:
    result = _rear_camera(
        value=value,
        button_label=button_label,
        help_text=help_text,
        key=key,
        default=value,
    )
    return result if isinstance(result, str) else None
