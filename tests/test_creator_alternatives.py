from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from photo_inventory.creator_alternatives import (
    _lexical_strength,
    _normalize_token,
    image_features,
    query_terms,
    rank_alternatives,
)


class LexicalSearchTests(unittest.TestCase):
    def test_polish_l_and_declensions_match_direct_vision_description(self):
        description = "Zbliżenie na pojedynczego wielbłąda na pustyni."
        for query in ("wielbłąd", "wielbłądy", "wielblady", "wielbłądów"):
            with self.subTest(query=query):
                passed, strength = _lexical_strength(query, [description])
                self.assertTrue(passed)
                self.assertEqual(strength, 1.0)
        self.assertEqual(_normalize_token("wielbłądów"), "wielblad")

    def test_controlled_stemming_matches_polish_inflections_without_motif_aliases(self):
        with patch("photo_inventory.creator_alternatives._NORMALIZED_MOTIF_ALIASES", {}):
            self.assertTrue(_lexical_strength("skały", ["na wysokich skałach"])[0])
            self.assertTrue(_lexical_strength("wydmy", ["piaszczystych wydmach"])[0])
        self.assertEqual(query_terms("skały"), query_terms("skałach"))
        self.assertEqual(query_terms("wydmy"), query_terms("wydmach"))

    def test_stemming_does_not_join_window_and_wind_or_trim_short_words(self):
        self.assertEqual(query_terms("window"), ["window"])
        self.assertEqual(query_terms("wind"), ["wind"])
        self.assertNotEqual(query_terms("window"), query_terms("wind"))
        self.assertEqual(query_terms("auto"), ["auto"])
        self.assertEqual(query_terms("kawy"), ["kawy"])

    def test_short_polish_and_english_motif_aliases(self):
        pairs = [
            ("góry", "w górach"),
            ("kawa", "filiżanka kawy"),
            ("camel", "Zbliżenie na pojedynczego wielbłąda..."),
            ("camels", "Zbliżenie na pojedynczego wielbłąda..."),
            ("coffee", "filiżanka kawy"),
        ]
        for query, description in pairs:
            with self.subTest(query=query):
                passed, strength = _lexical_strength(query, [description])
                self.assertTrue(passed)
                self.assertEqual(strength, 1.0)
        self.assertIn("camel", image_features("Wielbłąd na wydmie")[1])

    def test_english_stop_words_and_partial_phrase_strength(self):
        query = "herd of camels in the desert"
        partial, strength = _lexical_strength(query, ["Stado wielbłądów idących przez pustynię"])
        full, full_strength = _lexical_strength(query, ["Herd camels desert"])
        self.assertTrue(partial)
        self.assertGreaterEqual(strength, 0.50)
        self.assertLess(strength, 0.85)
        self.assertTrue(full)
        self.assertEqual(full_strength, 1.0)
        self.assertFalse(_lexical_strength("of the in", ["desert camel"])[0])
        self.assertEqual(query_terms("herd of camels in the desert"), ["herd", "camels", "desert"])

    def test_explicit_note_has_higher_fallback_score_than_burst_inherited_note(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            ids = {"base": "000000000001", "explicit": "000000000002", "representative": "000000000003", "inherited": "000000000004"}
            photos = {
                photo_id: {"photo_id": photo_id, "relative_path": f"{key}.jpg"}
                for key, photo_id in ids.items()
            }
            (folder / "vision_notes.json").write_text(json.dumps({"photos": [
                {"photo_id": ids["explicit"], "vision_notes": "Wielbłąd na pustyni."},
                {"photo_id": ids["representative"], "vision_notes": "Wielbłąd na pustyni."},
            ]}), encoding="utf-8")
            moments = {"episodes": [{"moment_id": "m", "bursts": [
                {"burst_id": "base", "photo_ids": [ids["base"]]},
                {"burst_id": "pair", "photo_ids": [ids["representative"], ids["inherited"]]},
                {"burst_id": "explicit", "photo_ids": [ids["explicit"]]},
            ]}]}
            result = rank_alternatives(
                "test", ids["base"], folder, photos, moments, "camel",
                exclude_ids={ids["representative"]},
            )
            cards = result["similar"]
            self.assertEqual([card["photo_id"] for card in cards], [ids["explicit"], ids["inherited"]])
            self.assertEqual([card["match_source"] for card in cards], ["lexical", "lexical"])
            self.assertTrue(all(card["similarity"] is None for card in cards))


if __name__ == "__main__":
    unittest.main()
