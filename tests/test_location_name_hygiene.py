"""Offline tests: place-label hygiene (commercial types, infrastructure noise, bilingual names).

Realistic record shapes from an Oman trip. No network: the socket is blocked in the re-pick tests.
"""
from __future__ import annotations

import unittest
from unittest.mock import patch

from photo_inventory import locations as L
from photo_inventory.ai import place_facts as PF

LAT, LON = 23.2, 58.6
M = 1 / 111195.0  # degrees of latitude per metre

NOISE_NAME = "محطة طوي اعتير الفرعية للكهرباء جهد 33/11 كيلوفولت TawiAtair PSS"


def gplace(name, metres, *, primary="point_of_interest", types=None, reviews=None, rating=None, pid=None):
    place = {
        "id": pid or f"id-{name}",
        "displayName": {"text": name},
        "location": {"latitude": LAT + metres * M, "longitude": LON},
        "formattedAddress": "Tiwi, Dhofar, Oman",
        "primaryType": primary,
        "types": types if types is not None else [primary],
    }
    if reviews is not None:
        place["userRatingCount"] = reviews
    if rating is not None:
        place["rating"] = rating
    return place


def stop_doc(stop_extra=None, overrides=None):
    stop = {
        "stop_id": "stop_001", "lat": LAT, "lon": LON,
        "start_time": "2026-05-01T08:00:00", "end_time": "2026-05-01T09:00:00",
        "photo_count": 1, "video_count": 0, "items": ["day/a1.jpg"], "altitude_m": None,
        "place_label": "", "category": "", "region": "Dhofar, Oman", "country": "Oman", "candidates": [],
        "custom_label": "", "disabled": False,
    }
    stop.update(stop_extra or {})
    document = {
        "version": L.SCHEMA_VERSION, "enabled": True, "updated_at": "2026-05-01T10:00:00",
        "provider_summary": "google", "warnings": [], "stops": [stop], "in_transit": [], "items_without_gps": [],
    }
    if overrides is not None:
        document["item_overrides"] = overrides
    return document


def saved_candidate(label, *, primary, distance, reviews, rating, category="", pid=None):
    return {"place_label": label, "category": category, "distance_m": distance, "source": "google",
            "place_id": pid or f"pid-{label}", "rating": rating, "user_rating_count": reviews, "primary_type": primary}


class CommercialTypeTests(unittest.TestCase):
    def test_added_and_existing_commercial_types(self):
        for primary in ("italian_restaurant", "family_restaurant", "coffee_shop", "fishing_charter",
                        "jewelry_store", "parking_lot", "manufacturer", "resort_hotel", "hotel", "restaurant"):
            with self.subTest(primary=primary):
                self.assertTrue(L.is_commercial_primary_type(primary))

    def test_every_nature_and_culture_type_is_never_commercial(self):
        for primary in sorted(L.NATURE_CULTURE_TYPES):
            with self.subTest(primary=primary):
                self.assertFalse(L.is_commercial_primary_type(primary))

    def test_nature_names_with_commercial_words_stay_non_commercial(self):
        self.assertFalse(L.is_commercial_primary_type("tourist_attraction"))
        self.assertFalse(L.is_commercial_primary_type("museum"))

    def test_broad_words_do_not_make_a_type_commercial(self):
        for primary in ("government_office", "insurance_agency", "travel_agency", "car_repair", "service",
                        "farmers_market", "", None):
            with self.subTest(primary=primary):
                self.assertFalse(L.is_commercial_primary_type(primary))

    def test_narrow_suffixes_match(self):
        self.assertTrue(L.is_commercial_primary_type("electronics_store"))
        self.assertTrue(L.is_commercial_primary_type("sports_bar"))

    def test_junk_list_is_extended(self):
        for primary in ("parking_lot", "parking_garage", "manufacturer", "wholesaler", "warehouse",
                        "electrical_substation"):
            with self.subTest(primary=primary):
                self.assertTrue(L._is_junk_place({primary}))

    def test_place_facts_uses_the_same_classification(self):
        self.assertIs(PF.NATURE_CULTURE_TYPES, L.NATURE_CULTURE_TYPES)
        place = {"name": "Helvaci Ali", "primary_type": "coffee_shop", "category": ""}
        self.assertTrue(PF.is_commercial_place(place))


class PriorityAndRankingTests(unittest.TestCase):
    def test_commercial_primary_does_not_lift_to_high_from_secondary_types(self):
        priority = L.place_priority(["fishing_charter", "tourist_attraction"], "fishing_charter")
        self.assertNotEqual(priority, L.PRIORITY_HIGH)

    def test_hotel_keeps_high_priority(self):
        self.assertEqual(L.place_priority(["resort_hotel", "tourist_attraction"], "resort_hotel"), L.PRIORITY_HIGH)

    def test_old_call_without_primary_still_works(self):
        self.assertEqual(L.place_priority(["tourist_attraction"]), L.PRIORITY_HIGH)
        self.assertEqual(L.place_priority(["store"]), L.PRIORITY_LOW_RANK)

    def test_juweira_hotel_beats_a_charter_with_a_secondary_attraction_type(self):
        places = [
            gplace("Arabian Fly Sport Fishing", 63, primary="fishing_charter",
                   types=["fishing_charter", "tourist_attraction", "point_of_interest"], reviews=43, rating=4.6),
            gplace("Juweira Boutique Hotel", 53, primary="resort_hotel", types=["resort_hotel", "lodging"],
                   reviews=2825, rating=4.7, pid="pid-juweira"),
        ]
        chosen = L.choose_google_place(places, LAT, LON)
        self.assertEqual(chosen["place_label"], "Juweira Boutique Hotel")
        self.assertEqual(chosen["place_id"], "pid-juweira")

    def test_nature_with_reviews_beats_nearby_cafe_and_restaurant(self):
        places = [
            gplace("Helvaci Ali", 0, primary="coffee_shop", reviews=900, rating=4.8),
            gplace("Olive Restaurant", 10, primary="italian_restaurant", reviews=3000, rating=4.9),
            gplace("Wadi Shab", 150, primary="tourist_attraction", reviews=600, rating=4.7, pid="pid-wadi"),
        ]
        self.assertEqual(L.choose_google_place(places, LAT, LON)["place_label"], "Wadi Shab")

    def test_parking_lot_never_becomes_the_main_place(self):
        places = [gplace("Car Park", 10, primary="parking_lot", reviews=500, rating=4.0),
                  gplace("Quiet Spot", 150, reviews=8, rating=4.5)]
        self.assertEqual(L.choose_google_place(places, LAT, LON)["place_label"], "Quiet Spot")


class InfrastructureNoiseTests(unittest.TestCase):
    def test_mixed_noise_is_rejected_whole_even_with_a_high_type(self):
        noise = gplace(NOISE_NAME, 20, primary="tourist_attraction", reviews=40, rating=4.1)
        self.assertIsNone(L.choose_google_place([noise], LAT, LON))

    def test_noise_is_dropped_and_a_real_place_wins(self):
        places = [gplace(NOISE_NAME, 20, primary="tourist_attraction", reviews=40, rating=4.1),
                  gplace("Wadi Shab", 150, primary="tourist_attraction", reviews=600, rating=4.7)]
        chosen = L.choose_google_place(places, LAT, LON)
        self.assertEqual(chosen["place_label"], "Wadi Shab")
        self.assertFalse(any("TawiAtair" in c["place_label"] or "محطة" in c["place_label"] for c in chosen["candidates"]))

    def test_noise_never_reaches_the_ai_context_from_a_saved_file(self):
        doc = stop_doc({"place_label": NOISE_NAME, "category": "Stacja", "candidates": []})
        info = L.build_ai_location_context(doc)["by_item"]
        self.assertEqual(info["day/a1.jpg"]["place"], "")
        self.assertNotIn("TawiAtair", str(L.build_ai_location_context(doc)))

    def test_saved_substation_english_label_is_not_sent(self):
        doc = stop_doc({"place_label": "Tawi Atair Sub Station", "category": "Power station"})
        self.assertEqual(L.build_ai_location_context(doc)["by_item"]["day/a1.jpg"]["place"], "")

    def test_typed_custom_label_is_never_filtered(self):
        doc = stop_doc({"place_label": NOISE_NAME}, overrides={"day/a1.jpg": {"custom_label": "TawiAtair PSS"}})
        self.assertEqual(L.build_ai_location_context(doc)["by_item"]["day/a1.jpg"]["place"], "TawiAtair PSS")


class BilingualNameTests(unittest.TestCase):
    def test_normalize_keeps_the_latin_part_of_a_bilingual_label(self):
        self.assertEqual(L.normalize_bilingual_place_label("Iftalqoot Beach | شاطئ افتلقوت"), "Iftalqoot Beach")

    def test_normalize_keeps_pure_non_latin_for_translation(self):
        self.assertEqual(L.normalize_bilingual_place_label("شاطئ افتلقوت"), "شاطئ افتلقوت")

    def test_normalize_rejects_noise_and_codes(self):
        self.assertEqual(L.normalize_bilingual_place_label(NOISE_NAME), "")
        self.assertEqual(L.normalize_bilingual_place_label("محطة 33/11"), "")
        self.assertEqual(L.normalize_bilingual_place_label("Stacja 33/11 kV"), "")

    def test_fresh_bilingual_google_name_is_cleaned(self):
        chosen = L.choose_google_place(
            [gplace("Iftalqoot Beach | شاطئ افتلقوت", 30, primary="beach", reviews=300, rating=4.6)], LAT, LON)
        self.assertEqual(chosen["place_label"], "Iftalqoot Beach")

    def test_pure_non_latin_fresh_name_stays_as_a_candidate(self):
        chosen = L.choose_google_place(
            [gplace("شاطئ افتلقوت", 30, primary="beach", reviews=300, rating=4.6, pid="pid-ift")], LAT, LON)
        self.assertEqual(chosen["place_label"], "شاطئ افتلقوت")
        self.assertEqual(chosen["place_id"], "pid-ift")

    def test_saved_bilingual_label_reads_clean_in_the_ai_context(self):
        doc = stop_doc({"place_label": "Iftalqoot Beach | شاطئ افتلقوت", "category": "Plaża"})
        self.assertEqual(L.build_ai_location_context(doc)["by_item"]["day/a1.jpg"]["place"], "Iftalqoot Beach")

    def test_saved_bilingual_label_passes_the_curiosity_gate(self):
        doc = stop_doc({"place_label": "Iftalqoot Beach | شاطئ افتلقوت", "category": "Plaża",
                        "candidates": [saved_candidate("Iftalqoot Beach | شاطئ افتلقوت", primary="beach",
                                                       distance=30, reviews=300, rating=4.6)]})
        place = PF.document_places(doc)[0]
        self.assertEqual(place["name"], "Iftalqoot Beach")
        self.assertTrue(PF.is_curiosity_candidate(place))

    def test_typed_custom_label_is_not_rewritten(self):
        doc = stop_doc({"place_label": "Iftalqoot Beach | شاطئ افتلقوت"},
                       overrides={"day/a1.jpg": {"custom_label": "شاطئ افتلقوت"}})
        self.assertEqual(PF.document_places(doc)[0]["name"], "شاطئ افتلقوت")


class PlaceFactsCommercialTests(unittest.TestCase):
    def curiosity_like(self, name, primary, category=""):
        return {"name": name, "primary_type": primary, "category": category, "place_id": "p",
                "user_rating_count": 500, "rating": 4.7}

    def test_restaurants_and_charters_are_commercial_and_not_curiosities(self):
        for name, primary in (("Olive Restaurant", "italian_restaurant"), ("Helvaci Ali", "coffee_shop"),
                              ("Arabian Fly Sport Fishing", "fishing_charter")):
            with self.subTest(name=name):
                place = self.curiosity_like(name, primary)
                self.assertTrue(PF.is_commercial_place(place))
                self.assertFalse(PF.is_curiosity_candidate(place))

    def test_same_type_without_a_commercial_word_is_now_commercial_too(self):
        # Before: 'Olive' with italian_restaurant passed as a curiosity; the flag depended on the name words.
        place = self.curiosity_like("Olive", "italian_restaurant")
        self.assertTrue(PF.is_commercial_place(place))
        self.assertFalse(PF.is_curiosity_candidate(place))

    def test_custom_label_still_passes_for_a_commercial_place(self):
        place = {**self.curiosity_like("Olive Restaurant", "italian_restaurant"), "custom_label": "Olive Restaurant"}
        self.assertTrue(PF.is_curiosity_candidate(place))


class TranslationRankingTests(unittest.TestCase):
    def test_translated_park_is_not_outranked_by_a_nearby_restaurant(self):
        arabic = "حديقة أشجار التبلدي"
        stop = {
            "place_label": arabic, "category": "Park", "place_id": "pid-park", "rating": 4.6,
            "user_rating_count": 80, "primary_type": "tourist_attraction",
            "candidates": [
                saved_candidate(arabic, primary="tourist_attraction", distance=60, reviews=80, rating=4.6,
                                category="Park", pid="pid-park"),
                saved_candidate("Olive Restaurant", primary="italian_restaurant", distance=20, reviews=3000,
                                rating=4.9, category="Italian restaurant"),
            ],
        }
        cache = L.PlaceNameCache(None)
        cache.put("pid-park", arabic, "Baobab Trees")
        self.assertEqual(L.apply_name_translations([stop], cache), 1)
        self.assertEqual(stop["place_label"], "Baobab Trees")
        scores = {c["place_label"]: L._stored_candidate_score(c) for c in stop["candidates"]}
        self.assertGreater(scores["Baobab Trees"], scores["Olive Restaurant"])


class OfflineRepickTests(unittest.TestCase):
    """Saved files only: no network, no writes."""

    def setUp(self):
        blocked = patch("socket.socket", side_effect=AssertionError("network used"))
        blocked.start()
        self.addCleanup(blocked.stop)

    def saved_stop(self, **extra):
        return {
            "place_label": "Arabian Fly Sport Fishing", "category": "Fishing charter", "place_id": "pid-charter",
            "rating": 4.6, "user_rating_count": 43, "primary_type": "fishing_charter",
            "candidates": [
                saved_candidate("Arabian Fly Sport Fishing", primary="fishing_charter", distance=63, reviews=43,
                                rating=4.6, category="Fishing charter"),
                saved_candidate("Juweira Boutique Hotel", primary="resort_hotel", distance=53, reviews=2825,
                                rating=4.7, category="Hotel / resort", pid="pid-juweira"),
            ],
            **extra,
        }

    def test_untouched_stop_is_repicked_to_the_saved_hotel(self):
        info = L.resolve_item_location(stop_doc(self.saved_stop()), "day/a1.jpg")
        self.assertEqual(info["active_label"], "Juweira Boutique Hotel")
        self.assertEqual(info["place_id"], "pid-juweira")
        self.assertEqual(info["category"], "Hotel / resort")

    def test_user_custom_label_wins_over_the_repick(self):
        info = L.resolve_item_location(stop_doc(self.saved_stop(custom_label="Moja plaża")), "day/a1.jpg")
        self.assertEqual(info["active_label"], "Moja plaża")

    def test_item_override_wins_over_the_repick(self):
        doc = stop_doc(self.saved_stop(), overrides={"day/a1.jpg": {"custom_label": "", "disabled": False}})
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertEqual(info["place_label"], "Arabian Fly Sport Fishing")  # a file with an override is never re-picked
        self.assertEqual(info["active_label"], "Arabian Fly Sport Fishing")

    def test_stop_without_saved_candidates_keeps_its_label(self):
        stop = self.saved_stop()
        stop["candidates"] = []
        self.assertEqual(L.resolve_item_location(stop_doc(stop), "day/a1.jpg")["active_label"],
                         "Arabian Fly Sport Fishing")

    def test_a_better_label_already_in_place_is_not_changed(self):
        stop = self.saved_stop(place_label="Juweira Boutique Hotel", category="Hotel / resort",
                               primary_type="resort_hotel", place_id="pid-juweira")
        self.assertEqual(L.resolve_item_location(stop_doc(stop), "day/a1.jpg")["active_label"],
                         "Juweira Boutique Hotel")

    def test_disabled_stop_is_not_repicked(self):
        info = L.resolve_item_location(stop_doc(self.saved_stop(disabled=True)), "day/a1.jpg")
        self.assertFalse(info["active_label"])


if __name__ == "__main__":
    unittest.main()
