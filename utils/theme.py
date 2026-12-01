"""Shared visual theme for the Streamlit pages."""

import streamlit as st


def apply_theme() -> None:
    st.markdown(
        """
        <style>
        :root { color-scheme: light; }
        .stApp, [data-testid="stAppViewContainer"] {
            background: #f6f8f5;
            color: #203227;
        }
        [data-testid="stAppViewContainer"] .block-container {
            max-width: 1320px;
            padding-top: 1.6rem;
            animation: page-enter .35s ease-out;
        }
        [data-testid="stSidebar"] { background: #eef2ec; }
        .stApp h1, .stApp h2, .stApp h3, .stApp p, .stApp label,
        .stApp [data-testid="stWidgetLabel"],
        .stApp [data-testid="stMarkdownContainer"] {
            color: #203227 !important;
        }
        .page-hero {
            padding: 1.6rem 1.8rem;
            margin: 0 0 1.2rem;
            border: 1px solid rgba(24, 118, 74, .10);
            border-radius: 20px;
            background: linear-gradient(120deg, #e6f4ea 0%, #f1f7ed 48%, #eef5ff 100%);
            box-shadow: 0 10px 28px rgba(37, 73, 52, .07);
            animation: page-enter .45s ease-out;
        }
        .page-hero h1 {
            margin: 0 0 .45rem;
            color: #16452e !important;
            letter-spacing: -.025em;
        }
        .page-hero p {
            margin: 0;
            color: #43584a !important;
        }
        [data-testid="stButton"] > button {
            border-radius: 11px;
            transition: transform .15s ease, box-shadow .15s ease;
        }
        [data-testid="stButton"] > button:hover {
            transform: translateY(-1px);
            box-shadow: 0 5px 16px rgba(24, 118, 74, .16);
        }
        @keyframes page-enter {
            from { opacity: 0; transform: translateY(6px); }
            to { opacity: 1; transform: translateY(0); }
        }
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: .01ms !important;
                transition-duration: .01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
