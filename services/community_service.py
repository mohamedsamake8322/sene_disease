"""Small Supabase REST client for the producer community."""

from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests


class CommunityError(RuntimeError):
    """Raised when authentication or a community request fails."""


class CommunityService:
    def __init__(self, url: str, anon_key: str, timeout: int = 15) -> None:
        self.url = url.rstrip("/")
        self.anon_key = anon_key
        self.timeout = timeout
        parsed_url = urlparse(self.url)
        local_hosts = {"localhost", "127.0.0.1"}
        is_local_http = (
            parsed_url.scheme == "http" and parsed_url.hostname in local_hosts
        )
        if (
            not parsed_url.netloc
            or parsed_url.username
            or parsed_url.password
            or not (parsed_url.scheme == "https" or is_local_http)
        ):
            raise ValueError("SUPABASE_URL doit être une URL HTTPS valide.")
        if not self.anon_key:
            raise ValueError("SUPABASE_ANON_KEY est requis.")

    def _request(
        self,
        method: str,
        path: str,
        *,
        access_token: Optional[str] = None,
        params: Optional[Dict[str, str]] = None,
        json_body: Optional[Dict[str, Any]] = None,
        prefer: Optional[str] = None,
    ) -> Any:
        headers = {
            "apikey": self.anon_key,
            "Authorization": f"Bearer {access_token or self.anon_key}",
        }
        if json_body is not None:
            headers["Content-Type"] = "application/json"
        if prefer:
            headers["Prefer"] = prefer

        try:
            response = requests.request(
                method,
                f"{self.url}{path}",
                headers=headers,
                params=params,
                json=json_body,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise CommunityError(f"Connexion au service communautaire impossible : {exc}") from exc

        if not response.ok:
            try:
                error = response.json()
            except ValueError:
                error = {}
            if not isinstance(error, dict):
                error = {}
            message = (
                error.get("msg")
                or error.get("message")
                or error.get("error_description")
                or response.text
                or f"HTTP {response.status_code}"
            )
            raise CommunityError(f"Erreur Supabase ({response.status_code}) : {message}")

        if not response.content:
            return None
        return response.json()

    def sign_up(self, email: str, password: str, display_name: str) -> Dict[str, Any]:
        result = self._request(
            "POST",
            "/auth/v1/signup",
            json_body={
                "email": email.strip(),
                "password": password,
                "data": {"display_name": display_name.strip()},
            },
        )
        if not isinstance(result, dict):
            raise CommunityError("Réponse inattendue pendant la création du compte.")
        return result

    def sign_in(self, email: str, password: str) -> Dict[str, Any]:
        result = self._request(
            "POST",
            "/auth/v1/token?grant_type=password",
            json_body={"email": email.strip(), "password": password},
        )
        if not isinstance(result, dict) or not result.get("access_token"):
            raise CommunityError("La connexion n’a pas renvoyé de session valide.")
        return result

    def refresh_session(self, refresh_token: str) -> Dict[str, Any]:
        result = self._request(
            "POST",
            "/auth/v1/token?grant_type=refresh_token",
            json_body={"refresh_token": refresh_token},
        )
        if not isinstance(result, dict) or not result.get("access_token"):
            raise CommunityError("La session a expiré. Reconnectez-vous.")
        return result

    def sign_out(self, access_token: str) -> None:
        self._request("POST", "/auth/v1/logout", access_token=access_token)

    def list_posts(
        self, access_token: Optional[str] = None, topic: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        params = {
            "select": (
                "id,title,body,topic,crop,created_at,author_id,"
                "author:community_profiles!community_posts_author_id_fkey"
                "(display_name,role)"
            ),
            "is_published": "eq.true",
            "order": "created_at.desc",
            "limit": "40",
        }
        if topic:
            params["topic"] = f"eq.{topic}"
        result = self._request(
            "GET",
            "/rest/v1/community_posts",
            access_token=access_token,
            params=params,
        )
        if not isinstance(result, list):
            raise CommunityError("La liste des discussions a un format inattendu.")
        return result

    def create_post(
        self,
        access_token: str,
        title: str,
        body: str,
        topic: str,
        crop: Optional[str],
    ) -> None:
        self._request(
            "POST",
            "/rest/v1/community_posts",
            access_token=access_token,
            json_body={
                "title": title.strip(),
                "body": body.strip(),
                "topic": topic,
                "crop": crop.strip() if crop else None,
            },
            prefer="return=minimal",
        )

    def list_comments(
        self, post_id: str, access_token: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        result = self._request(
            "GET",
            "/rest/v1/community_comments",
            access_token=access_token,
            params={
                "select": (
                    "id,post_id,body,created_at,author_id,"
                    "author:community_profiles!community_comments_author_id_fkey"
                    "(display_name,role)"
                ),
                "post_id": f"eq.{post_id}",
                "order": "created_at.asc",
            },
        )
        if not isinstance(result, list):
            raise CommunityError("La liste des réponses a un format inattendu.")
        return result

    def create_comment(self, access_token: str, post_id: str, body: str) -> None:
        self._request(
            "POST",
            "/rest/v1/community_comments",
            access_token=access_token,
            json_body={"post_id": post_id, "body": body.strip()},
            prefer="return=minimal",
        )
