"""Entrée unique de l’application Sènè Disease."""

import streamlit as st

is_french = st.session_state.get("lang", "fr") == "fr"
pages = {
    "Sènè Disease": [
        st.Page(
            "ui/streamlit_page.py",
            title="Diagnostic" if is_french else "Diagnosis",
            icon="🌿",
            default=True,
        ),
        st.Page(
            "ui/history_page.py",
            title="Historique" if is_french else "Photo history",
            icon="🖼️",
        ),
        st.Page(
            "ui/community_page.py",
            title="Communauté" if is_french else "Community",
            icon="🤝",
        ),
        st.Page(
            "ui/assistant_page.py",
            title="Assistance" if is_french else "Assistant",
            icon="💬",
        ),
    ]
}

st.navigation(pages).run()
