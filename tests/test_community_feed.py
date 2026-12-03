import unittest

from services.community_feed import filter_posts


class CommunityFeedTests(unittest.TestCase):
    def setUp(self):
        self.posts = [
            {
                "id": "new",
                "title": "Taches sur tomate",
                "body": "Besoin d'aide",
                "topic": "disease",
                "crop": "Tomate",
                "created_at": "2026-12-03T10:00:00+00:00",
                "author": {"display_name": "Awa"},
            },
            {
                "id": "old",
                "title": "Culture du mil",
                "body": "Conseils de saison",
                "topic": "culture",
                "crop": "Mil",
                "created_at": "2026-12-02T10:00:00+00:00",
                "author": {"display_name": "Moussa"},
            },
        ]

    def test_search_is_case_insensitive_across_post_content(self):
        results = filter_posts(self.posts, query="TOMATE")
        self.assertEqual([post["id"] for post in results], ["new"])

    def test_topic_and_crop_filters_can_be_combined(self):
        results = filter_posts(self.posts, topic="disease", crop="tomate")
        self.assertEqual([post["id"] for post in results], ["new"])
        self.assertEqual(
            filter_posts(self.posts, topic="disease", crop="mil"),
            [],
        )

    def test_sort_order_is_explicit(self):
        newest = filter_posts(self.posts)
        oldest = filter_posts(self.posts, oldest_first=True)
        self.assertEqual([post["id"] for post in newest], ["new", "old"])
        self.assertEqual([post["id"] for post in oldest], ["old", "new"])


if __name__ == "__main__":
    unittest.main()
