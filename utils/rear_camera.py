"""Mobile camera component that requests the environment-facing camera."""

from pathlib import Path
from typing import Optional

import streamlit.components.v1 as components


def _declare_rear_camera_component():
    return components.declare_component(
        "sene_disease_rear_camera",
        path=str(
            Path(__file__).resolve().parents[1]
            / "ui"
            / "components"
            / "rear_camera"
        ),
    )


def rear_camera_input(
    *,
    value: Optional[str],
    version: int,
    key: str,
    button_label: str,
    help_text: str,
    retake_label: str,
    size_error: str,
    read_error: str,
    preview_alt: str,
) -> Optional[str]:
    result = _declare_rear_camera_component()(
        value=value,
        version=version,
        button_label=button_label,
        help_text=help_text,
        retake_label=retake_label,
        size_error=size_error,
        read_error=read_error,
        preview_alt=preview_alt,
        key=key,
        default=value,
    )
    return result if isinstance(result, str) else None
