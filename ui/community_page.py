"""Producer discussions backed by Supabase Auth and PostgREST."""

import os
import time
from typing import Any, Dict, Optional

import streamlit as st

from services.community_service import CommunityError, CommunityService
from utils.i18n import get_lang, language_selector


st.set_page_config(page_title="Sènè Disease — Communauté", page_icon="🤝", layout="wide")

st.markdown(
    """
    <style>
    .community-hero {
        padding: 1.6rem 1.8rem;
        margin: 0 0 1.2rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #e6f4ea, #eef5ff);
        animation: arrive .45s ease-out;
    }
    @keyframes arrive {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

language_selector(container="sidebar")
IS_FR = get_lang() == "fr"
TEXT = {
    "title": "🤝 Farmers Community" if IS_FR else "🤝 Farmers Community",
    "tagline": (
        "Le savoir agricole se partage. Échangez avec les producteurs et les experts."
        if IS_FR
        else "Agricultural knowledge grows when shared. Connect with producers and experts."
    ),
    "facebook": "🌐 Rejoindre la communauté Facebook" if IS_FR else "🌐 Join the Facebook community",
    "setup": "Le forum n’est pas encore connecté à Supabase." if IS_FR else "The forum is not connected to Supabase yet.",
    "setup_help": (
        "Ajoutez `SUPABASE_URL` et `SUPABASE_ANON_KEY` aux secrets Streamlit après avoir "
        "créé les tables avec la migration fournie."
        if IS_FR
        else "Add `SUPABASE_URL` and `SUPABASE_ANON_KEY` to Streamlit secrets after applying the supplied migration."
    ),
    "account": "Votre espace" if IS_FR else "Your account",
    "login": "Connexion" if IS_FR else "Sign in",
    "signup": "Créer un compte" if IS_FR else "Create account",
    "email": "Adresse e-mail" if IS_FR else "Email address",
    "password": "Mot de passe" if IS_FR else "Password",
    "display_name": "Nom affiché dans le forum" if IS_FR else "Forum display name",
    "login_button": "Se connecter" if IS_FR else "Sign in",
    "signup_button": "Créer mon compte" if IS_FR else "Create my account",
    "email_confirmation": (
        "Compte créé. Vérifiez votre e-mail pour confirmer l’inscription, puis connectez-vous."
        if IS_FR
        else "Account created. Check your email to confirm, then sign in."
    ),
    "connected_as": "Connecté en tant que" if IS_FR else "Signed in as",
    "signout": "Se déconnecter" if IS_FR else "Sign out",
    "new_post": "✍️ Partager une question ou une expérience" if IS_FR else "✍️ Share a question or experience",
    "post_title": "Titre" if IS_FR else "Title",
    "post_body": "Votre message" if IS_FR else "Your message",
    "topic": "Thème" if IS_FR else "Topic",
    "crop": "Culture concernée (facultatif)" if IS_FR else "Related crop (optional)",
    "publish": "Publier" if IS_FR else "Publish",
    "login_to_post": "Connectez-vous pour publier ou répondre." if IS_FR else "Sign in to post or reply.",
    "discussions": "🌾 Discussions récentes" if IS_FR else "🌾 Recent discussions",
    "no_posts": "Aucune discussion pour le moment. Lancez le premier échange !" if IS_FR else "No discussions yet. Start the first conversation!",
    "open_thread": "💬 Ouvrir la discussion" if IS_FR else "💬 Open discussion",
    "replies": "Réponses" if IS_FR else "Replies",
    "reply": "Votre réponse" if IS_FR else "Your reply",
    "send_reply": "Envoyer la réponse" if IS_FR else "Send reply",
    "choose_topic": "Tous les thèmes" if IS_FR else "All topics",
    "public_note": (
        "Les discussions sont visibles publiquement. Une connexion est nécessaire pour publier."
        if IS_FR
        else "Discussions are public. Sign-in is required to publish."
    ),
}

TOPICS = {
    "general": "Général" if IS_FR else "General",
    "culture": "Cultures et pratiques" if IS_FR else "Crops and practices",
    "disease": "Maladies et ravageurs" if IS_FR else "Diseases and pests",
    "market": "Marché et débouchés" if IS_FR else "Markets",
    "expert": "Question à un expert" if IS_FR else "Ask an expert",
}


def _read_config() -> Dict[str, str]:
    try:
        secrets = st.secrets.to_dict()
    except (FileNotFoundError, KeyError):
        secrets = {}
    return {
        "url": str(secrets.get("SUPABASE_URL") or os.getenv("SUPABASE_URL") or "").strip(),
        "key": str(
            secrets.get("SUPABASE_ANON_KEY")
            or os.getenv("SUPABASE_ANON_KEY")
            or ""
        ).strip(),
        "facebook": str(
            secrets.get("FACEBOOK_COMMUNITY_URL")
            or os.getenv("FACEBOOK_COMMUNITY_URL")
            or ""
        ).strip(),
    }


def _service_or_none() -> Optional[CommunityService]:
    config = _read_config()
    if not config["url"] or not config["key"]:
        return None
    return CommunityService(config["url"], config["key"])


def _active_access_token(service: CommunityService) -> Optional[str]:
    session = st.session_state.get("community_auth")
    if not isinstance(session, dict):
        return None
    if float(session.get("expires_at", 0)) > time.time() + 30:
        return str(session.get("access_token") or "") or None

    refresh_token = session.get("refresh_token")
    if not refresh_token:
        st.session_state.pop("community_auth", None)
        st.warning(
            "Votre session a expiré. Reconnectez-vous."
            if IS_FR
            else "Your session expired. Please sign in again."
        )
        return None
    try:
        refreshed = service.refresh_session(str(refresh_token))
    except CommunityError as exc:
        st.session_state.pop("community_auth", None)
        st.warning(
            f"Votre session a expiré : {exc}"
            if IS_FR
            else f"Your session expired: {exc}"
        )
        return None
    _store_session(refreshed, str(session.get("display_name") or ""))
    return str(refreshed["access_token"])


def _store_session(payload: Dict[str, Any], display_name: str = "") -> None:
    user = payload.get("user") or {}
    st.session_state["community_auth"] = {
        "access_token": payload["access_token"],
        "refresh_token": payload.get("refresh_token"),
        "expires_at": time.time() + int(payload.get("expires_in", 3600)),
        "display_name": (
            display_name
            or (user.get("user_metadata") or {}).get("display_name")
            or user.get("email", "").split("@", maxsplit=1)[0]
        ),
    }


def _render_auth(service: CommunityService) -> Optional[str]:
    session = st.session_state.get("community_auth")
    token = _active_access_token(service)
    if token and isinstance(session, dict):
        col_user, col_button = st.columns([4, 1])
        col_user.caption(f"{TEXT['connected_as']} **{session.get('display_name', '')}**")
        if col_button.button(TEXT["signout"], key="community_sign_out"):
            try:
                service.sign_out(token)
                st.session_state.pop("community_auth", None)
                st.rerun()
            except CommunityError as exc:
                st.error(str(exc))
        return token

    login_tab, signup_tab = st.tabs([TEXT["login"], TEXT["signup"]])
    with login_tab:
        with st.form("community_login_form"):
            email = st.text_input(TEXT["email"], key="community_login_email")
            password = st.text_input(TEXT["password"], type="password", key="community_login_password")
            submitted = st.form_submit_button(TEXT["login_button"], use_container_width=True)
        if submitted:
            try:
                _store_session(service.sign_in(email, password))
                st.rerun()
            except CommunityError as exc:
                st.error(str(exc))

    with signup_tab:
        with st.form("community_signup_form"):
            display_name = st.text_input(TEXT["display_name"], max_chars=50)
            email = st.text_input(TEXT["email"], key="community_signup_email")
            password = st.text_input(
                TEXT["password"],
                type="password",
                help="8 caractères minimum" if IS_FR else "At least 8 characters",
            )
            submitted = st.form_submit_button(TEXT["signup_button"], use_container_width=True)
        if submitted:
            if len(display_name.strip()) < 2:
                st.error("Le nom affiché doit contenir au moins 2 caractères." if IS_FR else "Display name must contain at least 2 characters.")
            elif len(password) < 8:
                st.error("Le mot de passe doit contenir au moins 8 caractères." if IS_FR else "Password must contain at least 8 characters.")
            else:
                try:
                    result = service.sign_up(email, password, display_name)
                    if result.get("access_token"):
                        _store_session(result, display_name)
                        st.rerun()
                    else:
                        st.success(TEXT["email_confirmation"])
                except CommunityError as exc:
                    st.error(str(exc))
    return None


def _author_name(record: Dict[str, Any]) -> str:
    author = record.get("author") or {}
    if isinstance(author, list):
        author = author[0] if author else {}
    name = author.get("display_name") if isinstance(author, dict) else None
    role = author.get("role") if isinstance(author, dict) else None
    badge = " · 🎓 Expert" if role == "expert" and IS_FR else (
        " · 🎓 Expert" if role == "expert" else ""
    )
    return f"{name or 'Producteur'}{badge}"


def _topic_label(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return TOPICS.get(value, value)


st.markdown(
    f'<div class="community-hero"><h1>{TEXT["title"]}</h1><p>{TEXT["tagline"]}</p></div>',
    unsafe_allow_html=True,
)

config = _read_config()
if config["facebook"]:
    st.link_button(TEXT["facebook"], config["facebook"], use_container_width=True)
else:
    st.caption("Configurez `FACEBOOK_COMMUNITY_URL` pour afficher le lien Facebook.")
st.caption(TEXT["public_note"])
st.divider()

try:
    service = _service_or_none()
except ValueError as exc:
    st.error(f"Configuration Supabase invalide : {exc}" if IS_FR else f"Invalid Supabase configuration: {exc}")
    st.stop()
    raise RuntimeError("The Supabase configuration is invalid.")

if service is None:
    st.info(TEXT["setup"])
    st.code(
        'SUPABASE_URL = "https://<project>.supabase.co"\n'
        'SUPABASE_ANON_KEY = "<publishable-anon-key>"\n'
        'FACEBOOK_COMMUNITY_URL = "https://facebook.com/<votre-page>"',
        language="toml",
    )
    st.caption(TEXT["setup_help"])
    st.stop()
    raise RuntimeError("Supabase is required to continue.")

access_token = _render_auth(service)
topic_labels: Dict[str, Optional[str]] = {TEXT["choose_topic"]: None}
topic_labels.update({label: topic for topic, label in TOPICS.items()})
selected_label = st.selectbox(TEXT["topic"], list(topic_labels), key="community_topic_filter")
selected_topic = topic_labels[selected_label]

if access_token:
    with st.expander(TEXT["new_post"], expanded=False):
        with st.form("community_new_post_form", clear_on_submit=True):
            title = st.text_input(TEXT["post_title"], max_chars=120)
            topic_label = st.selectbox(TEXT["topic"], list(TOPICS.values()), key="community_post_topic")
            crop = st.text_input(TEXT["crop"], max_chars=80)
            body = st.text_area(TEXT["post_body"], max_chars=5000, height=140)
            submitted = st.form_submit_button(TEXT["publish"], type="primary")
        if submitted:
            topic = next(key for key, label in TOPICS.items() if label == topic_label)
            if len(title.strip()) < 5 or len(body.strip()) < 10:
                st.error("Ajoutez un titre (5 caractères) et un message (10 caractères) au minimum." if IS_FR else "Please provide a title (5 characters) and message (10 characters) at minimum.")
            else:
                try:
                    service.create_post(access_token, title, body, topic, crop)
                    st.success("Discussion publiée !" if IS_FR else "Discussion published!")
                    st.rerun()
                except CommunityError as exc:
                    st.error(str(exc))
else:
    st.info(TEXT["login_to_post"])

st.subheader(TEXT["discussions"])
try:
    posts = service.list_posts(access_token, selected_topic)
except CommunityError as exc:
    st.error(str(exc))
    st.stop()
    raise RuntimeError("Could not load community discussions.")

if not posts:
    st.info(TEXT["no_posts"])

selected_post_id = st.session_state.get("community_selected_post")
if not isinstance(selected_post_id, str):
    selected_post_id = None
for post in posts:
    with st.container(border=True):
        st.markdown(f"### {post.get('title', '')}")
        st.caption(
            f"👤 {_author_name(post)}  ·  "
            f"🏷️ {_topic_label(post.get('topic'))}"
            + (f"  ·  🌱 {post['crop']}" if post.get("crop") else "")
            + (f"  ·  {str(post.get('created_at', ''))[:10]}" if post.get("created_at") else "")
        )
        st.write(post.get("body", ""))
        if st.button(
            TEXT["open_thread"],
            key=f"community_open_{post['id']}",
            type="secondary",
        ):
            st.session_state["community_selected_post"] = post["id"]
            st.rerun()

if selected_post_id:
    current_post = next((post for post in posts if post.get("id") == selected_post_id), None)
    if current_post is None:
        st.session_state.pop("community_selected_post", None)
    else:
        st.divider()
        st.subheader(f"💬 {current_post.get('title', '')}")
        try:
            comments = service.list_comments(str(selected_post_id), access_token)
        except CommunityError as exc:
            st.error(str(exc))
            comments = []
        if comments:
            for comment in comments:
                with st.container(border=True):
                    st.caption(f"👤 {_author_name(comment)}  ·  {str(comment.get('created_at', ''))[:10]}")
                    st.write(comment.get("body", ""))
        else:
            st.caption("Pas encore de réponse." if IS_FR else "No replies yet.")

        if access_token:
            with st.form("community_comment_form", clear_on_submit=True):
                reply = st.text_area(TEXT["reply"], max_chars=3000)
                submitted = st.form_submit_button(TEXT["send_reply"], type="primary")
            if submitted:
                if not reply.strip():
                    st.error("La réponse ne peut pas être vide." if IS_FR else "Reply cannot be empty.")
                else:
                    try:
                        service.create_comment(access_token, str(selected_post_id), reply)
                        st.rerun()
                    except CommunityError as exc:
                        st.error(str(exc))
        else:
            st.info(TEXT["login_to_post"])
