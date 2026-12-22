from __future__ import annotations

import json
from datetime import datetime
import math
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


class MomentAndGeoRankingTests(unittest.TestCase):
    base_id = "000000000001"

    @staticmethod
    def _photo(photo_id, *, taken_at=None, gps=None, media_type="photo"):
        photo = {"photo_id": photo_id, "relative_path": f"{photo_id}.jpg", "media_type": media_type}
        if taken_at is not None:
            photo["taken_at"] = taken_at
        if gps is not None:
            photo["gps"] = gps
        return photo

    @staticmethod
    def _gps(latitude, longitude):
        return {
            "latitude_decimal_degrees": latitude,
            "longitude_decimal_degrees": longitude,
        }

    def rank(self, photos, *, query="", moments=None, notes=None, vision_config=None, **kwargs):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            if notes:
                (folder / "vision_notes.json").write_text(json.dumps({
                    "photos": [
                        {"photo_id": photo_id, "vision_notes": note}
                        for photo_id, note in notes.items()
                    ],
                }), encoding="utf-8")
            return rank_alternatives(
                "test", self.base_id, folder, photos, moments or {"episodes": []}, query,
                vision_config=vision_config, **kwargs,
            )

    def test_time_window_collects_other_bursts_and_sorts_by_absolute_delta(self):
        base = self._photo(self.base_id, taken_at="2025-01-01T16:00:00+04:00")
        photos = {
            self.base_id: base,
            "000000000002": self._photo("000000000002", taken_at="2025-01-01T11:59:00Z"),
            "000000000003": self._photo("000000000003", taken_at="2025-01-01T12:02:00Z"),
            "000000000004": self._photo("000000000004", taken_at="2025-01-01T12:10:00Z"),
            "000000000005": self._photo("000000000005", taken_at="2025-01-01T11:50:00Z"),
            "000000000006": self._photo("000000000006", taken_at="2025-01-01T13:00:00Z"),
            "000000000007": self._photo("000000000007", taken_at="2025-01-01T13:00:01Z"),
            "000000000008": self._photo("000000000008", taken_at="2025-01-01T12:05:00"),
        }
        moments = {"episodes": [{"moment_id": "only-some-frames", "bursts": [
            {"burst_id": "base", "photo_ids": [self.base_id, "000000000007"]},
        ]}]}
        result = self.rank(photos, moments=moments)
        self.assertEqual(
            [card["photo_id"] for card in result["same_moment"]],
            [
                "000000000002", "000000000003", "000000000004",
                "000000000005", "000000000006",
            ],
        )

    def test_base_time_and_gps_are_read_before_media_type_filtering(self):
        base_time = "2025-01-01T12:00:00Z"
        video_id = "abcdef123456"
        photos = {
            self.base_id: self._photo(
                self.base_id, taken_at=base_time, gps=self._gps(0, 0), media_type="photo",
            ),
            video_id: self._photo(
                video_id, taken_at="2025-01-01T12:30:00Z", gps=self._gps(0.01, 0), media_type="video",
            ),
        }
        result = self.rank(photos, media_type="video")
        self.assertEqual([card["photo_id"] for card in result["same_moment"]], [video_id])

    def test_video_base_window_is_timed_from_clip_end(self):
        # The clip starts at 12:00:00. A fragment ending at 12:00:37.6 makes the
        # later candidate (12:01:00) closer in time than the early one (12:00:02).
        photos = {
            self.base_id: self._photo(self.base_id, taken_at="2025-01-01T12:00:00Z", media_type="video"),
            "000000000002": self._photo("000000000002", taken_at="2025-01-01T12:00:02Z"),
            "000000000003": self._photo("000000000003", taken_at="2025-01-01T12:01:00Z"),
        }
        from_start = self.rank(photos)
        from_end = self.rank(photos, base_offset_s=37.6)
        self.assertEqual([card["photo_id"] for card in from_start["same_moment"]], ["000000000002", "000000000003"])
        self.assertEqual([card["photo_id"] for card in from_end["same_moment"]], ["000000000003", "000000000002"])
        for result in (from_start, from_end):
            ids = [card["photo_id"] for card in result["same_moment"] + result["similar"]]
            self.assertNotIn(self.base_id, ids)

    def test_video_offset_keeps_naive_and_aware_times_on_their_own_axis(self):
        photos = {
            self.base_id: self._photo(self.base_id, taken_at="2025-01-01T12:00:00", media_type="video"),
            "000000000002": self._photo("000000000002", taken_at="2025-01-01T12:01:00"),
            "000000000003": self._photo("000000000003", taken_at="2025-01-01T12:01:00Z"),
        }
        result = self.rank(photos, base_offset_s=37.6)
        self.assertEqual([card["photo_id"] for card in result["same_moment"]], ["000000000002"])

    def test_video_offset_rejects_invalid_values(self):
        photos = {self.base_id: self._photo(self.base_id, taken_at="2025-01-01T12:00:00Z", media_type="video")}
        for value in (-1.0, float("nan"), float("inf"), 604801, True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.rank(photos, base_offset_s=value)

    def test_video_base_without_embedding_still_matches_text_and_time(self):
        photos = {
            self.base_id: self._photo(self.base_id, taken_at="2025-01-01T12:00:00Z", media_type="video"),
            # Outside the same-moment window, so it can only arrive through the text match.
            "000000000002": self._photo("000000000002", taken_at="2025-01-01T15:00:00Z"),
        }
        result = self.rank(
            photos, query="wielbłąd", base_offset_s=5.0,
            notes={"000000000002": "Wielbłąd na wydmie."},
        )
        self.assertEqual([card["photo_id"] for card in result["similar"]], ["000000000002"])
        self.assertEqual(result["similar"][0]["match_source"], "lexical")
        self.assertNotIn(self.base_id, [card["photo_id"] for card in result["similar"]])

    def test_time_ties_prefer_known_closer_gps_then_missing_gps(self):
        photos = {
            self.base_id: self._photo(
                self.base_id, taken_at="2025-01-01T12:00:00Z", gps=self._gps(0, 0),
            ),
            "000000000002": self._photo("000000000002", taken_at="2025-01-01T12:05:00Z"),
            "000000000003": self._photo(
                "000000000003", taken_at="2025-01-01T12:05:00Z", gps=self._gps(0, 0.02),
            ),
            "000000000004": self._photo(
                "000000000004", taken_at="2025-01-01T12:05:00Z", gps=self._gps(0, 0.001),
            ),
        }
        result = self.rank(photos)
        self.assertEqual(
            [card["photo_id"] for card in result["same_moment"]],
            ["000000000004", "000000000003", "000000000002"],
        )

    def test_within_radius_is_same_moment_and_far_candidate_remains_queryable(self):
        base_time = "2025-01-01T12:00:00Z"
        base = self._photo(self.base_id, taken_at=base_time, gps=self._gps(0, 0))
        nearby_id, distant_id = "000000000002", "000000000003"
        photos = {
            self.base_id: base,
            nearby_id: self._photo(nearby_id, taken_at=base_time, gps=self._gps(0.02, 0)),
            distant_id: self._photo(distant_id, taken_at=base_time, gps=self._gps(0, 0.04)),
        }
        notes = {photo_id: "Wielbłąd na pustyni." for photo_id in photos}

        nearby = self.rank(photos, notes=notes)
        self.assertEqual([card["photo_id"] for card in nearby["same_moment"]], [nearby_id])

        searched = self.rank(photos, query="camel", notes=notes)
        self.assertEqual([card["photo_id"] for card in searched["same_moment"]], [nearby_id])
        self.assertEqual([card["photo_id"] for card in searched["similar"]], [distant_id])

        def vector(score):
            return [score, math.sqrt(1.0 - score * score)]

        image_match = self.rank(
            photos, notes=notes,
            embeddings={self.base_id: [1.0, 0.0], nearby_id: vector(0.95), distant_id: vector(0.90)},
            vision_config={"category_mismatch_penalty": 0.0},
        )
        self.assertEqual([card["photo_id"] for card in image_match["same_moment"]], [nearby_id])
        self.assertEqual([card["photo_id"] for card in image_match["similar"]], [distant_id])

    def test_missing_gps_on_either_photo_keeps_time_match(self):
        base_time = "2025-01-01T12:00:00Z"
        cases = (
            (
                self._photo(self.base_id, taken_at=base_time),
                self._photo("000000000002", taken_at=base_time, gps=self._gps(0, 0.05)),
            ),
            (
                self._photo(self.base_id, taken_at=base_time, gps=self._gps(0, 0)),
                self._photo("000000000002", taken_at=base_time, gps=self._gps(True, 0.05)),
            ),
        )
        for base, candidate in cases:
            with self.subTest(base_gps=base.get("gps"), candidate_gps=candidate.get("gps")):
                result = self.rank({self.base_id: base, candidate["photo_id"]: candidate})
                self.assertEqual([card["photo_id"] for card in result["same_moment"]], [candidate["photo_id"]])

    def test_same_moment_limit_does_not_block_overflow_from_text_search(self):
        base_time = "2025-01-01T12:00:00Z"
        ids = ["000000000002", "000000000003", "000000000004"]
        photos = {self.base_id: self._photo(self.base_id, taken_at=base_time)}
        photos.update({
            photo_id: self._photo(
                photo_id, taken_at=f"2025-01-01T12:0{index}:00Z",
            )
            for index, photo_id in enumerate(ids, start=1)
        })
        notes = {photo_id: "Wielbłąd na pustyni." for photo_id in photos}
        result = self.rank(
            photos, query="camel", notes=notes,
            vision_config={"same_moment_max_results": 1},
        )
        self.assertEqual([card["photo_id"] for card in result["same_moment"]], [ids[0]])
        self.assertEqual([card["photo_id"] for card in result["similar"]], ids[1:])

        unqueried = self.rank(
            photos, notes=notes,
            vision_config={"same_moment_max_results": 1},
        )
        self.assertEqual([card["photo_id"] for card in unqueried["same_moment"]], [ids[0]])
        self.assertEqual([card["photo_id"] for card in unqueried["similar"]], ids[1:])

    def test_legacy_moment_fallback_uses_alternatives_bursts_and_episode_ids(self):
        for moments, expected, excluded in (
            (
                {"episodes": [{"alternatives": {self.base_id: ["a", "b", "c"]}}]},
                ["b"], {"a"},
            ),
            (
                {"episodes": [{"bursts": [{"photo_ids": [self.base_id, "a", "b"]}]}]},
                ["a"], set(),
            ),
            (
                {"episodes": [{"photo_ids": [self.base_id, "a", "b"]}]},
                ["a"], set(),
            ),
        ):
            with self.subTest(moments=moments):
                photos = {photo_id: self._photo(photo_id) for photo_id in (self.base_id, "a", "b", "c")}
                result = self.rank(
                    photos, moments=moments, exclude_ids=excluded,
                    vision_config={"same_moment_max_results": 1},
                )
                self.assertEqual([card["photo_id"] for card in result["same_moment"]], expected)

    def test_invalid_gps_coordinates_are_rejected(self):
        invalid_coordinates = (
            (None, 0.0), (True, 0.0), (float("nan"), 0.0), (float("inf"), 0.0),
            (91.0, 0.0), (0.0, 181.0),
        )
        for latitude, longitude in invalid_coordinates:
            with self.subTest(latitude=latitude, longitude=longitude):
                photos = {
                    self.base_id: self._photo(
                        self.base_id, taken_at="2025-01-01T12:00:00Z", gps=self._gps(0, 0),
                    ),
                    "000000000002": self._photo(
                        "000000000002", taken_at="2025-01-01T12:00:00Z",
                        gps=self._gps(latitude, longitude),
                    ),
                }
                result = self.rank(photos)
                self.assertEqual([card["photo_id"] for card in result["same_moment"]], ["000000000002"])

    def test_empty_query_sorts_overflow_and_far_frames_by_time_then_gps(self):
        near_id = "000000000002"
        overflow_a, overflow_b = "000000000003", "000000000004"
        beyond_radius, missing_gps = "000000000005", "000000000006"
        later_id, outside_window, undated_id = "000000000007", "000000000008", "000000000009"
        photos = {
            self.base_id: self._photo(
                self.base_id, taken_at="2025-01-01T12:00:00Z", gps=self._gps(0, 0),
            ),
            near_id: self._photo(
                near_id, taken_at="2025-01-01T12:01:00Z", gps=self._gps(0, 0.001),
            ),
            overflow_a: self._photo(
                overflow_a, taken_at="2025-01-01T12:02:00Z", gps=self._gps(0, 0.01),
            ),
            overflow_b: self._photo(
                overflow_b, taken_at="2025-01-01T12:02:00Z", gps=self._gps(0, 0.01),
            ),
            beyond_radius: self._photo(
                beyond_radius, taken_at="2025-01-01T12:02:00Z", gps=self._gps(0, 0.04),
            ),
            missing_gps: self._photo(missing_gps, taken_at="2025-01-01T12:02:00Z"),
            later_id: self._photo(
                later_id, taken_at="2025-01-01T12:03:00Z", gps=self._gps(0, 0.005),
            ),
            outside_window: self._photo(
                outside_window, taken_at="2025-01-01T14:00:00Z", gps=self._gps(0, 0.001),
            ),
            undated_id: self._photo(undated_id, gps=self._gps(0, 0.001)),
        }
        photos[undated_id]["relative_path"] = "aaa-undated.jpg"
        moments = {"episodes": [{"moment_id": "burst", "bursts": [{
            "burst_id": "all-frames", "photo_ids": list(photos),
        }]}]}
        notes = {photo_id: "Wielbłąd na pustyni." for photo_id in photos}
        embeddings = {photo_id: [1.0, 0.0] for photo_id in photos}

        with (
            patch("photo_inventory.creator_alternatives.image_features", side_effect=AssertionError("visual matching ran")),
            patch("photo_inventory.creator_alternatives._lexical_strength", side_effect=AssertionError("lexical matching ran")),
        ):
            result = self.rank(
                photos,
                moments=moments,
                notes=notes,
                embeddings=embeddings,
                query_embedding=[1.0, 0.0],
                max_per_burst=1,
                vision_config={"same_moment_max_results": 1},
            )

        self.assertEqual([card["photo_id"] for card in result["same_moment"]], [near_id])
        similar = result["similar"]
        self.assertEqual(
            [card["photo_id"] for card in similar],
            [overflow_a, overflow_b, beyond_radius, missing_gps, later_id, outside_window, undated_id],
        )
        self.assertTrue(all("similarity" not in card for card in similar))

    def test_empty_query_displays_frames_chronologically_not_by_distance_from_base(self):
        # Base 15:18:22; an earlier frame (10:49) sits farther from the base than a
        # later one (15:40). The panel must list them in time order, not by |delta|.
        earlier, later = "000000000003", "000000000004"
        photos = {
            self.base_id: self._photo(self.base_id, taken_at="2026-12-02T15:18:22"),
            earlier: self._photo(earlier, taken_at="2026-12-02T10:49:04"),
            later: self._photo(later, taken_at="2026-12-02T15:40:00"),
        }
        result = self.rank(photos, vision_config={"same_moment_window_minutes": 5})
        self.assertEqual([card["photo_id"] for card in result["similar"]], [earlier, later])

    def test_empty_query_orders_timezone_aware_and_naive_times_on_one_timeline(self):
        # The earlier frame carries an explicit offset (same wall clock, local zone);
        # it must not be pushed behind the naive later frame.
        earlier, later = "000000000003", "000000000004"
        earlier_aware = datetime(2026, 12, 2, 10, 49, 4).astimezone().isoformat()
        photos = {
            self.base_id: self._photo(self.base_id, taken_at="2026-12-02T15:18:22"),
            earlier: self._photo(earlier, taken_at=earlier_aware),
            later: self._photo(later, taken_at="2026-12-02T15:40:00"),
        }
        result = self.rank(photos, vision_config={"same_moment_window_minutes": 5})
        self.assertEqual([card["photo_id"] for card in result["similar"]], [earlier, later])

    def test_whitespace_query_is_identical_to_empty_query(self):
        photos = {
            self.base_id: self._photo(self.base_id, taken_at="2025-01-01T12:00:00Z"),
            "000000000002": self._photo("000000000002", taken_at="2025-01-01T12:01:00Z"),
            "000000000003": self._photo("000000000003", taken_at="2025-01-01T14:00:00Z"),
        }
        empty = self.rank(photos, query="")
        whitespace = self.rank(photos, query="   ")
        self.assertEqual(whitespace, empty)

    def test_empty_query_respects_result_limit_without_burst_deduplication(self):
        candidate_ids = [f"00000000000{number}" for number in range(2, 7)]
        photos = {self.base_id: self._photo(self.base_id)}
        photos.update({
            photo_id: self._photo(photo_id)
            for photo_id in candidate_ids
        })
        for photo_id, name in zip(candidate_ids, ("Z.jpg", "a.jpg", "B.jpg", "c.jpg", "D.jpg")):
            photos[photo_id]["relative_path"] = name
        moments = {"episodes": [{"moment_id": "other-burst", "bursts": [{
            "burst_id": "all-candidates", "photo_ids": candidate_ids,
        }]}]}
        result = self.rank(
            photos, moments=moments, result_limit=3, max_per_burst=1,
        )
        self.assertEqual(
            [card["photo_id"] for card in result["similar"]],
            [candidate_ids[1], candidate_ids[2], candidate_ids[3]],
        )

    def test_missing_base_time_orders_candidate_times_then_paths_deterministically(self):
        dated_later, dated_earlier, undated = "000000000002", "000000000003", "000000000004"
        photos = {
            self.base_id: self._photo(self.base_id),
            dated_later: self._photo(dated_later, taken_at="2025-01-01T13:00:00Z"),
            dated_earlier: self._photo(dated_earlier, taken_at="2025-01-01T12:00:00Z"),
            undated: self._photo(undated),
        }
        photos[dated_later]["relative_path"] = "a-later.jpg"
        photos[dated_earlier]["relative_path"] = "z-earlier.jpg"
        photos[undated]["relative_path"] = "0-undated.jpg"
        result = self.rank(photos)
        self.assertEqual(
            [card["photo_id"] for card in result["similar"]],
            [dated_earlier, dated_later, undated],
        )


if __name__ == "__main__":
    unittest.main()
