from __future__ import annotations

import unittest

from photo_inventory.ai.style_metrics import METRIC_NAMES, compute_style_metrics


class StoryboardStyleMetricTests(unittest.TestCase):
    def test_media_filter_empty_ratio_and_polish_letter_digit_words(self):
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "photo-1", "caption": "Zażółć gęślą jaźń 2026."},
            {"scene_type": "video", "photo_id": "video-1", "caption": "Dwa słowa."},
            {"scene_type": "title_card", "photo_id": None, "caption": "To nie jest podpis."},
            {"scene_type": "photo", "photo_id": "photo-2", "caption": " \n\t "},
            {"scene_type": "photo", "caption": "Brak photo_id wyklucza scenę."},
        ]}
        metrics = compute_style_metrics(storyboard)
        self.assertEqual(metrics["media_scene_count"], 3)
        self.assertEqual(metrics["empty_caption_count"], 1)
        self.assertAlmostEqual(metrics["empty_caption_ratio"], 1 / 3)
        self.assertEqual(metrics["caption_word_count_total"], 6)
        self.assertEqual(metrics["caption_word_count_average"], 3.0)
        self.assertEqual(metrics["captions_over_14_words"], 0)
        self.assertTrue(all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in metrics.values()))
        self.assertEqual(tuple(metrics), METRIC_NAMES)

    def test_long_caption_threshold_is_strictly_more_than_fourteen_words(self):
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": "Jeden dwa trzy cztery pięć sześć siedem osiem dziewięć dziesięć jedenaście dwanaście trzynaście czternaście."},
            {"scene_type": "video", "photo_id": "v1", "caption": "Na zdjęciu widać ludzi idących powoli przez park w miękkim świetle późnego letniego popołudnia przy spokojnej rzece."},
        ]}
        metrics = compute_style_metrics(storyboard)
        self.assertEqual(metrics["captions_over_14_words"], 1)
        self.assertEqual(metrics["caption_word_count_total"], 31)

    def test_empty_caption_runs_are_broken_by_title_cards_and_nonmedia_scenes(self):
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": ""},
            {"scene_type": "video", "photo_id": "v1", "caption": "  "},
            {"scene_type": "title_card", "photo_id": None, "caption": ""},
            {"scene_type": "photo", "photo_id": "p2", "caption": ""},
            {"scene_type": "photo", "photo_id": "p3", "caption": "Koniec pauzy."},
            {"scene_type": "photo", "photo_id": "p4", "caption": ""},
            {"scene_type": "unknown", "photo_id": "x1", "caption": ""},
            {"scene_type": "photo", "photo_id": "p5", "caption": ""},
        ]}
        metrics = compute_style_metrics(storyboard)
        self.assertEqual(metrics["media_scene_count"], 6)
        self.assertEqual(metrics["empty_caption_count"], 5)
        self.assertEqual(metrics["empty_caption_run_count"], 4)

    def test_participle_tail_is_a_caption_ending_heuristic(self):
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": "Patrząc."},
            {"scene_type": "photo", "photo_id": "p2", "caption": "Wędrujemy dalej, idąc."},
            {"scene_type": "photo", "photo_id": "p3", "caption": "Drzwi zostały zamknięte."},
            {"scene_type": "photo", "photo_id": "p4", "caption": "Idąc przez park, zatrzymujemy się."},
        ]}
        metrics = compute_style_metrics(storyboard)
        self.assertEqual(metrics["participle_tail_count"], 3)

    def test_see_say_fragile_and_evaluative_checks_are_anchored_to_caption_beginnings(self):
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": "Na zdjęciu widać spokojną ulicę."},
            {"scene_type": "photo", "photo_id": "p2", "caption": "Widać, że droga skręca za drzewami."},
            {"scene_type": "photo", "photo_id": "p3", "caption": "Może to być początek ścieżki."},
            {"scene_type": "photo", "photo_id": "p4", "caption": "Być może wrócimy tu później."},
            {"scene_type": "photo", "photo_id": "p5", "caption": "Tutaj kończy się chodnik."},
            {"scene_type": "photo", "photo_id": "p6", "caption": "Piękny widok nad rzeką."},
            {"scene_type": "photo", "photo_id": "p7", "caption": "Ulica wygląda pięknie; na zdjęciu widać most."},
            {"scene_type": "photo", "photo_id": "p8", "caption": "Pięknie układa się światło na ścianie."},
        ]}
        metrics = compute_style_metrics(storyboard)
        self.assertEqual(metrics["see_say_opener_count"], 2)
        self.assertEqual(metrics["fragile_opener_count"], 3)
        self.assertEqual(metrics["evaluative_adjective_prefix_count"], 1)

    def test_repeated_two_word_openers_normalize_case_and_punctuation(self):
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": "„Zażółć,” gęślą jaźń."},
            {"scene_type": "photo", "photo_id": "p2", "caption": "ZAŻÓŁĆ gęślą wracamy."},
            {"scene_type": "photo", "photo_id": "p3", "caption": "Zażółć! gęślą idziemy."},
            {"scene_type": "photo", "photo_id": "p4", "caption": "Inny początek zdania."},
        ]}
        metrics = compute_style_metrics(storyboard)
        self.assertEqual(metrics["repeated_two_word_opener_excess"], 2)


if __name__ == "__main__":
    unittest.main()
