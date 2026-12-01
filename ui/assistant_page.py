"""Landing page for the future agronomic chat assistant."""

import streamlit as st

from utils.i18n import get_lang, language_selector
from utils.theme import apply_theme


st.set_page_config(page_title="Sènè Disease — Assistance", page_icon="💬", layout="wide")
apply_theme()
language_selector(container="sidebar")
is_french = get_lang() == "fr"

if is_french:
    st.markdown(
        """
        <div class="page-hero">
          <h1>💬 Assistance agronomique</h1>
          <p>Un espace pour poser vos questions et recevoir des réponses utiles, sourcées et adaptées aux cultures locales.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "🤖 L’assistant conversationnel est en préparation. "
        "Il ne donnera pas de recommandations de dosage avant l’intégration de sources officielles vérifiées."
    )
    st.markdown("### 🌱 Ce que nous préparons")
    st.markdown(
        "- Des réponses en français et dans les langues prévues pour les producteurs.\n"
        "- Des informations agronomiques reliées à des sources consultables.\n"
        "- Une orientation vers un expert quand le diagnostic ou le traitement reste incertain."
    )
    st.page_link("ui/community_page.py", label="🤝 Poser une question à la communauté")
else:
    st.markdown(
        """
        <div class="page-hero">
          <h1>💬 Agronomic assistance</h1>
          <p>A place to ask questions and receive useful, sourced guidance adapted to local crops.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "🤖 The conversational assistant is in preparation. "
        "It will not provide dosage recommendations until verified official sources are integrated."
    )
    st.markdown("### 🌱 What we are preparing")
    st.markdown(
        "- Answers in French and the languages planned for producers.\n"
        "- Agronomic information linked to traceable sources.\n"
        "- Referral to an expert when diagnosis or treatment remains uncertain."
    )
    st.page_link("ui/community_page.py", label="🤝 Ask the community")
