from __future__ import annotations

import unittest

from photo_inventory.ai.style_metrics import (
    CATALOG_PHRASES,
    METRIC_NAMES,
    caption_stems,
    compute_style_metrics,
    vision_notes_stem_overlap_average,
)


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

    def test_real_a_b_c_openers_and_negative_see_say_examples(self):
        captions = [
            "Spoglądamy na dolinę.",
            "Zza szyby samochodu obserwujemy krowę.",
            "W dole pod nami widać wrak.",
            "Obserwujemy łódź przy brzegu.",
            "Oglądamy most nad rzeką.",
            "Na zdjęciu widać ślady opon.",
            "W kadrze stoi niewielka łódź.",
            "Na kadrze widać fragment mostu.",
            "Zza szyby auta obserwujemy pola.",
            "Widok z tarasu zostaje na długo.",
            "Widzowie wrócili do sali.",
            "Dopiero przy człowieku widać rozmiar tej skały.",
        ]
        metrics = compute_style_metrics({"scenes": [
            {"scene_type": "photo", "photo_id": f"p{index}", "caption": caption}
            for index, caption in enumerate(captions, start=1)
        ]})
        self.assertEqual(metrics["see_say_opener_count"], 9)

    def test_evaluative_adjective_prefixes_scan_every_word_and_inflection(self):
        captions = [
            "Postój pod monumentalnymi, jasnymi skałami.",
            "Widok idealnym miejscem nie będzie.",
            "To idealne miejsce.",
            "Niezwykłego zamku nie sposób pomylić.",
            "Majestatycznego fragmentu nie zasłonią chmury.",
            "Wspaniałego widoku nie da się przeoczyć.",
            "Niesamowite ślady układają się w łuk.",
            "Niezapomniany detal został w pamięci.",
            "Spektakularny kontrast rozdziela dwie ściany.",
            "Przepiękny łuk zamyka kadr.",
            "Wyśmienity posiłek czeka przy stole.",
            "Zachwycający detal przyciąga wzrok.",
            "To idealne, niezwykłe miejsce.",
        ]
        metrics = compute_style_metrics({"scenes": [
            {"scene_type": "photo", "photo_id": f"p{index}", "caption": caption}
            for index, caption in enumerate(captions, start=1)
        ]})
        self.assertEqual(metrics["evaluative_adjective_prefix_count"], 14)

    def test_catalog_phrases_and_time_marker_openers_cover_polish_inflections(self):
        captions = [
            "Alicja w chuście na tle jasnych kolumn.",
            "Wspólna chwila w ciepłym świetle zachodzącego słońca.",
            "Stoisko w otoczeniu drzew, w scenerii placu i w towarzystwie rowerów.",
            "Poranek w górach.",
            "Wieczorny spacer przez osiedle.",
            "Wieczorem nad morzem.",
            "Rano ruszamy.",
            "Z rana w mieście.",
            "Południowy odpoczynek przy stoliku.",
            "Popołudniowy przystanek trwa krótko.",
            "Kolejnego ranka wróciliśmy na peron.",
            "Kolejnego dnia w trasie czekał postój.",
            "Następnego ranka ruszyliśmy dalej.",
            "W poniedziałek odebraliśmy auto.",
            "W środę odebraliśmy auto.",
            "Niedzielną przekąskę zjedliśmy w parku.",
            "Południe Włoch przywitało nas deszczem.",
            "Zamek na wzgórzu wygląda inaczej z bliska.",
        ]
        metrics = compute_style_metrics({"scenes": [
            {"scene_type": "photo", "photo_id": f"p{index}", "caption": caption}
            for index, caption in enumerate(captions, start=1)
        ]})
        self.assertEqual(metrics["catalog_phrase_count"], 5)
        self.assertEqual(metrics["time_marker_opener_count"], 13)
        self.assertEqual(CATALOG_PHRASES[0], "na tle")

    def test_photo_only_silence_metrics_exclude_video_cards_and_legacy_video_shapes(self):
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": " \t "},
            {"scene_type": "video", "media_type": "video", "photo_id": "v1", "caption": "",
             "clip_start_s": 0.0, "clip_end_s": 2.5, "video_audio": "muted"},
            {"scene_type": "title_card", "photo_id": None, "caption": ""},
            {"photo_id": "v2", "media_type": "video", "clip_start_s": 1.0,
             "video_audio": "on", "caption": "video marker"},
            {"scene_type": "photo", "media_type": "photo", "photo_id": "p2", "caption": "Kadr podpisany."},
        ]}
        metrics = compute_style_metrics(storyboard)
        self.assertEqual(metrics["media_scene_count"], 4)
        self.assertEqual(metrics["empty_caption_count"], 2)
        self.assertEqual(metrics["photo_only_scene_count"], 2)
        self.assertEqual(metrics["empty_photo_caption_count"], 1)
        self.assertEqual(metrics["empty_photo_caption_ratio"], 0.5)

    def test_stem_helper_is_deterministic_and_notes_overlap_uses_matching_media_only(self):
        self.assertEqual(caption_stems("Żółte, żółte łódki! 12345 x_y"), ("żółte", "łódki", "12345"))
        self.assertEqual(caption_stems("STRAẞE"), ("straß",), "stems use lowercase, not casefold expansion")
        storyboard = {"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": "Czerwona walizka czeka."},
            {"scene_type": "photo", "photo_id": "p2", "caption": "Krótki opis."},
            {"scene_type": "title_card", "photo_id": None, "caption": "Walizka czerwona."},
        ]}
        overlap = vision_notes_stem_overlap_average(storyboard, {
            "p1": "Walizka czerwona stoi obok peronu.",
        })
        self.assertAlmostEqual(overlap, 2 / 3)
        self.assertIsNone(vision_notes_stem_overlap_average(storyboard, {}))

    def test_first_person_plural_openers_are_approximate_photo_only_metrics(self):
        captions = [
            "Zwiedzamy hotel, zanim zacznie się upał.",
            "Oglądamy łodzie przy nabrzeżu.",
            "Wybraliśmy różową terenówkę.",
            "Szłyśmy ścieżką wzdłuż skał.",
            "Mamy widok na dolinę.",
            "Damy radę wejść na klif.",
            # Known rare false alarm: the noun homonym "Damy" matches the heuristic.
            "Damy w kapeluszach spacerują po deptaku.",
            "Bramy meczetu stoją otworem.",
            "Ramy okien wychodzą na zatokę.",
            "Dymy unoszą się nad brzegiem.",
            "Systemy nawadniania przecinają dolinę.",
            "Problemy z wiatrem mijają.",
            "Na plaży odpoczywamy pod parasolem.",
            "",
        ]
        scenes = [
            {"scene_type": "photo", "photo_id": f"p{index}", "caption": caption}
            for index, caption in enumerate(captions, start=1)
        ]
        scenes.append({"scene_type": "video", "photo_id": "v1", "caption": "Zwiedzamy starą twierdzę."})
        metrics = compute_style_metrics({"scenes": scenes})
        self.assertEqual(metrics["first_person_plural_opener_count"], 7)
        self.assertAlmostEqual(metrics["first_person_plural_opener_ratio"], 7 / 13)
        self.assertTrue(all(isinstance(value, (int, float)) and not isinstance(value, bool) for value in metrics.values()))

    def test_first_person_plural_opener_is_case_insensitive_and_zero_when_no_nonempty_photo_caption(self):
        uppercase = compute_style_metrics({"scenes": [
            {"scene_type": "photo", "photo_id": "p1", "caption": "ZWIEDZAMY hotel."},
        ]})
        self.assertEqual(uppercase["first_person_plural_opener_count"], 1)
        self.assertEqual(uppercase["first_person_plural_opener_ratio"], 1.0)
        empty = compute_style_metrics({"scenes": [
            {"scene_type": "photo", "photo_id": "p2", "caption": " \t "},
            {"scene_type": "video", "photo_id": "v1", "caption": "Oglądamy dolinę."},
            {"scene_type": "title_card", "photo_id": None, "caption": "Mamy widok."},
        ]})
        self.assertEqual(empty["first_person_plural_opener_count"], 0)
        self.assertEqual(empty["first_person_plural_opener_ratio"], 0.0)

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
