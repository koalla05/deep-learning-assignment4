"""Location spans must survive assembly, and reviewed batches must stay intact."""

import tempfile
import unittest
from pathlib import Path

from generation_pilot.preview_tools import assemble, build


class LocationAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.locations = {
            "city": {"resource_id": "city", "surface": "Чернівцях"},
            "street": {"resource_id": "street", "surface": "вул. Солом’янська, 28-б"},
        }

    def test_repeated_city_mentions_get_separate_spans(self):
        draft = "У <LOC_1> обмежили рух. Увечері у <LOC_2> відкриють проїзд."
        slots = [
            {"placeholder": "<LOC_1>", "resource_id": "city"},
            {"placeholder": "<LOC_2>", "resource_id": "city"},
        ]

        text, spans, mentions, edit_map = assemble(draft, slots, self.locations)

        self.assertEqual(text, "У Чернівцях обмежили рух. Увечері у Чернівцях відкриють проїзд.")
        self.assertEqual(mentions, ["Чернівцях", "Чернівцях"])
        self.assertEqual([text[start:end] for start, end in spans], mentions)
        self.assertLess(spans[0][1], spans[1][0])
        inserted_locations = [step for step in edit_map if step["kind"] == "location"]
        self.assertEqual([step["final_span"] for step in inserted_locations], spans)

    def test_emoji_does_not_shift_character_offsets(self):
        draft = "👨‍👩‍👧 У <LOC_1> обговорюють меню кафе\u0301."
        slots = [{"placeholder": "<LOC_1>", "resource_id": "city"}]

        text, spans, mentions, _ = assemble(draft, slots, self.locations)

        # The family emoji includes joiners; offsets count Unicode code points.
        self.assertEqual(spans, [[8, 17]])
        self.assertEqual(text[8:17], "Чернівцях")
        self.assertEqual(mentions, ["Чернівцях"])
        self.assertTrue(text.endswith("кафе\u0301."))

    def test_address_span_keeps_the_house_number_and_suffix(self):
        draft = "📍 Зустріч на <LOC_1>."
        slots = [{"placeholder": "<LOC_1>", "resource_id": "street"}]

        text, spans, mentions, _ = assemble(draft, slots, self.locations)

        self.assertEqual(text, "📍 Зустріч на вул. Солом’янська, 28-б.")
        self.assertEqual(mentions, ["вул. Солом’янська, 28-б"])
        start, end = spans[0]
        self.assertEqual(text[start:end], "вул. Солом’янська, 28-б")
        self.assertEqual(text[end:], ".")

    def test_post_without_locations_is_left_unchanged(self):
        draft = "Завтра прийому не буде."

        text, spans, mentions, _ = assemble(draft, [], self.locations)

        self.assertEqual(text, draft)
        self.assertEqual(spans, [])
        self.assertEqual(mentions, [])

    def test_each_declared_slot_must_appear_once(self):
        slots = [{"placeholder": "<LOC_1>", "resource_id": "city"}]
        invalid_drafts = {
            "used twice": "<LOC_1> і <LOC_1>",
            "not used": "У місті відновили рух.",
            "wrong slot": "У <LOC_2> відновили рух.",
        }

        for reason, draft in invalid_drafts.items():
            with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, "exactly once"):
                assemble(draft, slots, self.locations)

    def test_undeclared_or_malformed_slots_cannot_reach_the_final_text(self):
        invalid_drafts = {
            "undeclared location": "У <LOC_1> відновили рух.",
            "malformed slot": "У <LOC_bad> відновили рух.",
        }

        for reason, draft in invalid_drafts.items():
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                assemble(draft, [], self.locations)


class PreviewBatchTests(unittest.TestCase):
    def test_build_does_not_overwrite_an_existing_review(self):
        with tempfile.TemporaryDirectory() as directory:
            batch = Path(directory)
            records = batch / "candidates.jsonl"
            saved_review = '{"candidate_id": "preview_001", "review_status": "accepted"}\n'
            records.write_text(saved_review)

            with self.assertRaisesRegex(ValueError, "Candidates already exist"):
                build(batch)

            self.assertEqual(records.read_text(), saved_review)

    def test_recipe_revision_and_editorial_corrections_cannot_run_together(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "either a recipe revision or editorial"):
                build(Path(directory), apply_revision=True, apply_editorial=True)


if __name__ == "__main__":
    unittest.main()
