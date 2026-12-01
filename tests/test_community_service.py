import unittest
from unittest.mock import Mock, patch

from services.community_service import CommunityError, CommunityService


class CommunityServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = CommunityService(
            "https://example.supabase.co/",
            "test-anon-key",
        )

    def test_list_posts_uses_public_read_policy_and_returns_records(self):
        response = Mock(ok=True, content=b"[]")
        response.json.return_value = [
            {"id": "post-1", "title": "Tomate"}
        ]
        with patch(
            "services.community_service.requests.request",
            return_value=response,
        ) as request:
            posts = self.service.list_posts(topic="disease")

        self.assertEqual(posts[0]["id"], "post-1")
        call = request.call_args.kwargs
        self.assertEqual(call["headers"]["apikey"], "test-anon-key")
        self.assertEqual(
            call["headers"]["Authorization"],
            "Bearer test-anon-key",
        )
        self.assertEqual(call["params"]["topic"], "eq.disease")

    def test_create_post_sends_authenticated_content(self):
        response = Mock(ok=True, content=b"")
        with patch(
            "services.community_service.requests.request",
            return_value=response,
        ) as request:
            self.service.create_post(
                "user-access-token",
                "  Aidez-moi  ",
                "  Une question sur mes plants de tomate.  ",
                "disease",
                "tomato",
            )

        call = request.call_args.kwargs
        self.assertEqual(
            call["headers"]["Authorization"],
            "Bearer user-access-token",
        )
        self.assertEqual(
            call["json"],
            {
                "title": "Aidez-moi",
                "body": "Une question sur mes plants de tomate.",
                "topic": "disease",
                "crop": "tomato",
            },
        )

    def test_supabase_error_is_reported(self):
        response = Mock(ok=False, status_code=401, content=b"{}")
        response.json.return_value = {"message": "Invalid login credentials"}
        with patch(
            "services.community_service.requests.request",
            return_value=response,
        ):
            with self.assertRaisesRegex(CommunityError, "Invalid login credentials"):
                self.service.sign_in("farmer@example.test", "wrong-password")

    def test_rejects_non_https_and_lookalike_local_hosts(self):
        for url in (
            "http://example.supabase.co",
            "http://localhost.attacker.test",
            "https:///missing-host",
            "https://user:password@example.supabase.co",
        ):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    CommunityService(url, "test-anon-key")


if __name__ == "__main__":
    unittest.main()
