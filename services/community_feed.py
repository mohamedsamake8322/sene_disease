"""Local search, filters, and ordering for the latest community discussions."""

from typing import Any, Dict, List, Optional


def filter_posts(
    posts: List[Dict[str, Any]],
    *,
    query: str = "",
    topic: Optional[str] = None,
    crop: Optional[str] = None,
    oldest_first: bool = False,
) -> List[Dict[str, Any]]:
    search_term = query.strip().casefold()
    selected_crop = crop.strip().casefold() if crop else ""
    matching = []

    for post in posts:
        if topic and post.get("topic") != topic:
            continue
        post_crop = str(post.get("crop") or "")
        if selected_crop and post_crop.casefold() != selected_crop:
            continue

        author = post.get("author") or {}
        if isinstance(author, list):
            author = author[0] if author else {}
        author_name = (
            author.get("display_name", "")
            if isinstance(author, dict)
            else ""
        )
        searchable = " ".join(
            str(value or "")
            for value in (
                post.get("title"),
                post.get("body"),
                post_crop,
                post.get("topic"),
                author_name,
            )
        ).casefold()
        if search_term and search_term not in searchable:
            continue
        matching.append(post)

    return sorted(
        matching,
        key=lambda post: str(post.get("created_at") or ""),
        reverse=not oldest_first,
    )
