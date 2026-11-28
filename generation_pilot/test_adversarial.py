"""Related posts stay together, and AUC intervals keep their intended meaning."""

import unittest

import pandas as pd

from evaluation.domain_classifier import mask_cues
from generation_pilot.run_adversarial import (
    _bootstrap,
    _check_partition,
    _dependency_groups,
)


class DomainClassificationTests(unittest.TestCase):
    def test_masking_removes_formatting_but_keeps_the_place_name(self):
        post = "🚌 У Львові\n\nДеталі https://example.org/a та www.example.org 🧤"

        masked = mask_cues(post)

        self.assertEqual(masked.split(), ["У", "Львові", "Деталі", "та"])
        self.assertNotIn("\n", masked)

    def test_posts_from_the_same_source_parent_stay_together(self):
        posts = [
            {"template_family": "fit_weather_list", "parent_group_ids": ["source_101"]},
            {"template_family": "fit_weather_update", "parent_group_ids": ["source_101"]},
        ]

        morning_group, evening_group = _dependency_groups(posts)

        self.assertEqual(morning_group, evening_group)

    def test_a_post_using_two_parents_connects_both_groups(self):
        posts = [
            {"template_family": "fit_weather_brief", "parent_group_ids": ["source_101"]},
            {
                "template_family": "fit_weather_list",
                "parent_group_ids": ["source_101", "source_102"],
            },
            {"template_family": "fit_weather_update", "parent_group_ids": ["source_102"]},
        ]

        first_group, combined_group, last_group = _dependency_groups(posts)

        self.assertEqual(first_group, combined_group)
        self.assertEqual(combined_group, last_group)

    def test_shared_templates_are_grouped_without_merging_unrelated_posts(self):
        posts = [
            {"template_family": "fit_transport_brief", "parent_group_ids": []},
            {"template_family": "fit_transport_brief", "parent_group_ids": []},
            {"template_family": "fit_municipal_list", "parent_group_ids": []},
        ]

        first_group, reused_template_group, unrelated_group = _dependency_groups(posts)

        self.assertEqual(first_group, reused_template_group)
        self.assertNotEqual(first_group, unrelated_group)

    def test_related_posts_cannot_cross_the_fit_evaluation_split(self):
        posts = pd.DataFrame(
            [
                ("fit", "water_notice", "У Чернівцях відновили водопостачання.", 0),
                ("fit", "target_001", "🚧 Ремонт завершили, проїзд відкритий.", 1),
                ("evaluation", "water_notice", "У Чернівцях знову є вода.", 0),
                ("evaluation", "target_002", "Завтра автобуси курсуватимуть довше.", 1),
            ],
            columns=["domain_pool", "group_id", "text", "label"],
        )

        with self.assertRaisesRegex(ValueError, "dependency group"):
            _check_partition(posts)

    def test_bootstrap_compares_perfect_separation_with_tied_scores(self):
        # Label 0 is source text; label 1 is a target post.
        separated_scores = [
            {"example_id": "source_01", "label": 0, "group_id": "source_01", "score": 0.0},
            {"example_id": "source_02", "label": 0, "group_id": "source_02", "score": 0.1},
            {"example_id": "target_01", "label": 1, "group_id": "target_01", "score": 0.9},
            {"example_id": "target_02", "label": 1, "group_id": "target_02", "score": 1.0},
        ]
        tied_scores = [{**row, "score": 0.5} for row in separated_scores]

        intervals = _bootstrap(
            {"original": separated_scores, "synthetic": tied_scores}, samples=30, seed=42
        )

        self.assertEqual(intervals["original"], [1.0, 1.0])
        self.assertEqual(intervals["synthetic"], [0.5, 0.5])
        self.assertEqual(intervals["delta"], [0.5, 0.5])


if __name__ == "__main__":
    unittest.main()
