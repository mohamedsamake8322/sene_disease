"""Producer discussions backed by Supabase Auth and PostgREST."""

import html
import os
import time
from typing import Any, Dict, Optional

import streamlit as st

from services.community_service import CommunityError, CommunityService
from services.community_feed import filter_posts
from utils.i18n import get_lang, language_selector
from utils.theme import apply_theme


st.set_page_config(page_title="Sènè Disease — Communauté", page_icon="🤝", layout="wide")
apply_theme()
st.markdown(
    """
    <style>
    .community-intro {
        position: relative;
        overflow: hidden;
    }
    .community-intro::after {
        content: "🌱";
        position: absolute;
        right: 2rem;
        bottom: .1rem;
        font-size: 4.5rem;
        opacity: .13;
        transform: rotate(-12deg);
        pointer-events: none;
    }
    .community-eyebrow {
        margin-bottom: .35rem !important;
        color: #18764a !important;
        font-size: .76rem;
        font-weight: 750;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .community-feed-card {
        padding: 1.15rem 1.3rem;
        margin: .2rem 0 .65rem;
        border: 1px solid rgba(32, 76, 49, .12);
        border-radius: 16px;
        background: linear-gradient(145deg, #ffffff, #f8fbf7);
        box-shadow: 0 5px 18px rgba(37, 73, 52, .055);
        transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
        animation: community-enter .32s ease-out both;
    }
    .community-feed-card:hover {
        transform: translateY(-2px);
        border-color: rgba(24, 118, 74, .3);
        box-shadow: 0 10px 24px rgba(37, 73, 52, .1);
    }
    .community-feed-meta {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: .45rem;
        margin-bottom: .65rem;
        color: #637368;
        font-size: .78rem;
    }
    .community-pill {
        display: inline-block;
        padding: .22rem .58rem;
        border: 1px solid #dcebe0;
        border-radius: 999px;
        background: #edf6ef;
        color: #286044;
        font-weight: 650;
    }
    .community-feed-card h3 {
        margin: .15rem 0 .55rem;
        color: #193d2b !important;
        font-size: 1.18rem;
        line-height: 1.4;
    }
    .community-feed-copy {
        margin: 0;
        color: #3e5145 !important;
        font-size: .94rem;
        line-height: 1.65;
        white-space: pre-wrap;
        overflow-wrap: anywhere;
    }
    .community-feed-author {
        margin-top: .9rem;
        color: #64746a;
        font-size: .82rem;
    }
    @keyframes community-enter {
        from { opacity: 0; transform: translateY(7px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @media (prefers-reduced-motion: reduce) {
        .community-feed-card { animation: none; transition: none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

language_selector(container="sidebar")
IS_FR = get_lang() == "fr"
TEXT = {
    "title": "🤝 Communauté agricole" if IS_FR else "🤝 Farmers Community",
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
    "no_results": "Aucune discussion ne correspond à ces filtres. Modifiez la recherche ou les filtres." if IS_FR else "No discussions match these filters. Try changing your search or filters.",
    "open_thread": "💬 Ouvrir la discussion" if IS_FR else "💬 Open discussion",
    "replies": "Réponses" if IS_FR else "Replies",
    "reply": "Votre réponse" if IS_FR else "Your reply",
    "send_reply": "Envoyer la réponse" if IS_FR else "Send reply",
    "choose_topic": "Tous les thèmes" if IS_FR else "All topics",
    "choose_crop": "Toutes les cultures" if IS_FR else "All crops",
    "filter_crop": "Culture" if IS_FR else "Crop",
    "search_posts": "🔎 Rechercher dans les discussions récentes" if IS_FR else "🔎 Search recent discussions",
    "search_help": "La recherche porte sur les 40 discussions les plus récentes." if IS_FR else "Search covers the 40 most recent discussions.",
    "sort_by": "Trier par" if IS_FR else "Sort by",
    "sort_recent": "Plus récentes" if IS_FR else "Most recent",
    "sort_oldest": "Plus anciennes" if IS_FR else "Oldest",
    "results_count": "{count} discussion trouvée" if IS_FR else "{count} discussion found",
    "results_count_plural": "{count} discussions trouvées" if IS_FR else "{count} discussions found",
    "join_prompt": "Une question sur une culture, une maladie ou une pratique ? Partage ton expérience avec la communauté." if IS_FR else "Have a question about a crop, disease, or practice? Share your experience with the community.",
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
            or "https://www.facebook.com/share/1NihohX5Qc/"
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
    f'<div class="page-hero community-intro"><p class="community-eyebrow">SÈNÈ DISEASE · COMMUNITY</p>'
    f'<h1>{TEXT["title"]}</h1><p>{TEXT["tagline"]}</p></div>',
    unsafe_allow_html=True,
)

config = _read_config()
if config["facebook"]:
    st.link_button(TEXT["facebook"], config["facebook"], use_container_width=True)
else:
    st.caption("Configurez `FACEBOOK_COMMUNITY_URL` pour afficher le lien Facebook.")
st.caption(TEXT["public_note"])
st.caption(TEXT["join_prompt"])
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
        'SUPABASE_ANON_KEY = "<publishable-anon-key>"',
        language="toml",
    )
    st.caption(TEXT["setup_help"])
    st.stop()
    raise RuntimeError("Supabase is required to continue.")

access_token = _render_auth(service)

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
    posts = service.list_posts(access_token)
except CommunityError as exc:
    st.error(str(exc))
    st.stop()
    raise RuntimeError("Could not load community discussions.")

topic_labels: Dict[str, Optional[str]] = {TEXT["choose_topic"]: None}
topic_labels.update({label: topic for topic, label in TOPICS.items()})
crops = sorted(
    {
        str(post["crop"]).strip()
        for post in posts
        if post.get("crop") and str(post["crop"]).strip()
    },
    key=str.casefold,
)
filter_search_col, filter_topic_col, filter_crop_col = st.columns([1.5, 1, 1])
with filter_search_col:
    search_query = st.text_input(
        TEXT["search_posts"],
        key="community_search",
        help=TEXT["search_help"],
    )
with filter_topic_col:
    selected_topic_label = st.selectbox(
        TEXT["topic"],
        list(topic_labels),
        key="community_topic_filter",
    )
with filter_crop_col:
    selected_crop_label = st.selectbox(
        TEXT["filter_crop"],
        [TEXT["choose_crop"]] + crops,
        key="community_crop_filter",
    )

sort_label = st.radio(
    TEXT["sort_by"],
    [TEXT["sort_recent"], TEXT["sort_oldest"]],
    horizontal=True,
    key="community_sort_order",
)
selected_topic = topic_labels[selected_topic_label]
selected_crop = None if selected_crop_label == TEXT["choose_crop"] else selected_crop_label
visible_posts = filter_posts(
    posts,
    query=search_query,
    topic=selected_topic,
    crop=selected_crop,
    oldest_first=sort_label == TEXT["sort_oldest"],
)

if not posts:
    st.info(TEXT["no_posts"])
elif not visible_posts:
    st.info(TEXT["no_results"])
else:
    count_text = (
        TEXT["results_count"]
        if len(visible_posts) == 1
        else TEXT["results_count_plural"]
    )
    st.caption(count_text.format(count=len(visible_posts)))

selected_post_id = st.session_state.get("community_selected_post")
if not isinstance(selected_post_id, str):
    selected_post_id = None
for index, post in enumerate(visible_posts):
    title = html.escape(str(post.get("title") or ""))
    body = html.escape(str(post.get("body") or ""))
    topic = html.escape(_topic_label(post.get("topic")))
    crop = html.escape(str(post.get("crop") or ""))
    author = html.escape(_author_name(post))
    created_at = html.escape(str(post.get("created_at") or "")[:10])
    metadata = f'<span class="community-pill">{topic}</span>'
    if crop:
        metadata += f'<span class="community-pill">🌱 {crop}</span>'
    st.markdown(
        f'<article class="community-feed-card" style="animation-delay:{min(index, 8) * 35}ms">'
        f'<div class="community-feed-meta">{metadata}</div>'
        f'<h3>{title}</h3><p class="community-feed-copy">{body}</p>'
        f'<div class="community-feed-author">👤 {author} · {created_at}</div>'
        "</article>",
        unsafe_allow_html=True,
    )
    if st.button(
        TEXT["open_thread"],
        key=f"community_open_{post['id']}",
        type="secondary",
    ):
        st.session_state["community_selected_post"] = post["id"]
        st.rerun()

if selected_post_id:
    current_post = next(
        (post for post in posts if post.get("id") == selected_post_id),
        None,
    )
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
