"""Offline tests for the verified place-facts module (Google gate, Search Grounding, cache, verification)."""
from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from photo_inventory.ai import place_facts as PF
from photo_inventory.ai.client import AiError
from photo_inventory.ai import usage_log as _usage_log
_usage_log.set_sink(lambda line: None)  # quiet console in unit tests

NOW = datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc)


def place(name="Wadi Shab", *, place_id="pid-1", reviews=600, rating=4.7, primary="tourist_attraction",
          custom="", disabled=False, lat=23.2, lon=58.6, region="Tiwi, Dhofar, Oman", country="Oman"):
    return {
        "name": name, "place_id": place_id, "user_rating_count": reviews, "rating": rating,
        "primary_type": primary, "custom_label": custom, "user_disabled": disabled,
        "lat": lat, "lon": lon, "region": region, "country": country,
    }


class FakeModels:
    def __init__(self, responses=None, errors=None):
        self.responses = list(responses or [])
        self.errors = list(errors or [])
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.errors:
            error = self.errors.pop(0)
            if error is not None:
                raise error
        return self.responses.pop(0) if self.responses else SimpleNamespace(text="", candidates=[])


class FakeClient:
    def __init__(self, models):
        self.models = models


def response(text, supports=(), chunks=()):
    metadata = SimpleNamespace(grounding_supports=list(supports), grounding_chunks=list(chunks))
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(grounding_metadata=metadata)])


def support(text, indices):
    return SimpleNamespace(segment=SimpleNamespace(text=text, start_index=None, end_index=None),
                           grounding_chunk_indices=list(indices))


def chunk(title, uri):
    return SimpleNamespace(web=SimpleNamespace(title=title, uri=uri))


class GateTests(unittest.TestCase):
    def test_fewer_than_fifty_reviews_is_rejected_and_fifty_passes(self):
        self.assertFalse(PF.is_curiosity_candidate(place(reviews=49, rating=4.5)))
        self.assertTrue(PF.is_curiosity_candidate(place(reviews=50, rating=4.5)))

    def test_rating_below_four_is_rejected(self):
        self.assertFalse(PF.is_curiosity_candidate(place(reviews=2000, rating=3.9)))
        self.assertTrue(PF.is_curiosity_candidate(place(reviews=60, rating=4.0)))

    def test_commercial_types_are_rejected_even_with_thousands_of_reviews(self):
        for primary in ("lodging", "hotel", "restaurant", "store", "shopping_mall", "gas_station"):
            with self.subTest(primary=primary):
                self.assertFalse(PF.is_curiosity_candidate(place(primary=primary, reviews=3000, rating=4.8)))

    def test_generic_point_of_interest_needs_three_hundred_reviews(self):
        self.assertFalse(PF.is_curiosity_candidate(place(primary="point_of_interest", reviews=299, rating=4.5)))
        self.assertTrue(PF.is_curiosity_candidate(place(primary="point_of_interest", reviews=300, rating=4.0)))
        self.assertTrue(PF.is_curiosity_candidate(place(primary="establishment", reviews=400, rating=4.2)))

    def test_custom_label_bypasses_threshold_and_commercial_filter(self):
        self.assertTrue(PF.is_curiosity_candidate(place(primary="lodging", reviews=0, rating=None, custom="Mój punkt")))

    def test_brak_is_never_a_candidate_even_with_custom_label(self):
        self.assertFalse(PF.is_curiosity_candidate(place(custom="Mój punkt", disabled=True)))

    def test_without_google_data_only_clear_nature_or_heritage_with_latin_name(self):
        osm = {"name": "Wadi Shab", "place_id": "", "user_rating_count": None, "rating": None, "primary_type": ""}
        self.assertTrue(PF.is_curiosity_candidate(osm))
        self.assertFalse(PF.is_curiosity_candidate({**osm, "name": "Fazayah Cafe", "primary_type": "cafe"}))
        self.assertFalse(PF.is_curiosity_candidate({**osm, "name": "Dom Handlowy"}))
        self.assertFalse(PF.is_curiosity_candidate({**osm, "name": "زهور عرش الملهم", "primary_type": "natural_feature"}))
        self.assertTrue(PF.is_curiosity_candidate({**osm, "name": "Old Bridge", "primary_type": "natural_feature"}))

    def test_google_place_without_reviews_counts_as_zero_reviews(self):
        self.assertFalse(PF.is_curiosity_candidate(place(reviews=None, rating=None, primary="tourist_attraction")))


class SelectionTests(unittest.TestCase):
    def test_custom_first_then_popularity_times_rating_and_limit_ten(self):
        places = [place(f"Place {index}", place_id=f"p{index}", reviews=60 + index * 10, rating=4.1 + index * 0.05)
                  for index in range(12)]
        places.append(place("Mój punkt", place_id="", reviews=None, rating=None, custom="Mój punkt"))
        selected = PF.select_curiosity_places(places)
        self.assertEqual(len(selected), PF.MAX_CURIOSITY_PLACES)
        self.assertEqual(selected[0]["name"], "Mój punkt")
        scores = [PF.curiosity_score(item) for item in selected[1:]]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_same_place_id_is_deduplicated(self):
        selected = PF.select_curiosity_places([place("Wadi Shab", place_id="x"), place("Wadi Shab (2)", place_id="x")])
        self.assertEqual(len(selected), 1)


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "data" / "place_facts_cache.json"

    def tearDown(self):
        self.temp.cleanup()

    def test_keys_use_place_id_or_geo_with_prompt_version(self):
        self.assertEqual(PF.fact_key(place(place_id="abc")), "facts_v3:pid:abc")
        geo = PF.fact_key(place(place_id="", lat=23.2, lon=58.6))
        self.assertTrue(geo.startswith("facts_v3:geo:wadi shab|tiwi, dhofar, oman|oman|"))
        self.assertTrue(geo.endswith("23.200,58.600"))

    def test_ok_and_brak_are_both_stored_and_survive_reload(self):
        cache = PF.PlaceFactsCache(self.path)
        cache.put(PF.fact_key(place(place_id="a")), {"place_name": "A", "status": "ok", "fact": "Fakt o A dłuższy niż dwadzieścia znaków.",
                                     "sources": [{"title": "unesco.org", "uri": "https://unesco.org/a"}],
                                     "fetched_at": NOW.date().isoformat(), "model": "m"})
        cache.put(PF.fact_key(place(place_id="b")), {"place_name": "B", "status": "brak", "fact": "", "sources": [],
                                     "fetched_at": NOW.date().isoformat(), "model": "m"})
        cache.save()
        reloaded = PF.PlaceFactsCache(self.path)
        self.assertEqual(reloaded.get(PF.fact_key(place(place_id="a")), now=NOW)["status"], "ok")
        self.assertEqual(reloaded.get(PF.fact_key(place(place_id="b")), now=NOW)["status"], "brak")
        self.assertIsNotNone(PF.cached_fact(reloaded, place(place_id="a"), now=NOW))
        self.assertIsNone(PF.cached_fact(reloaded, place(place_id="b"), now=NOW))

    def test_entries_expire_after_180_days(self):
        cache = PF.PlaceFactsCache(self.path)
        cache.put("k", {"status": "ok", "fact": "x" * 30, "sources": [], "fetched_at": (NOW - timedelta(days=179)).date().isoformat()})
        self.assertIsNotNone(cache.get("k", now=NOW))
        cache.put("k", {"status": "ok", "fact": "x" * 30, "sources": [], "fetched_at": (NOW - timedelta(days=181)).date().isoformat()})
        self.assertIsNone(cache.get("k", now=NOW))

    def test_other_prompt_version_is_ignored(self):
        cache = PF.PlaceFactsCache(self.path)
        cache.entries["k"] = {"status": "ok", "fact": "x" * 30, "fetched_at": NOW.date().isoformat(),
                              "prompt_version": "facts_v0"}
        self.assertIsNone(cache.get("k", now=NOW))

    def test_corrupt_file_starts_empty(self):
        self.path.parent.mkdir(parents=True)
        self.path.write_text("{not json", encoding="utf-8")
        cache = PF.PlaceFactsCache(self.path)
        self.assertTrue(cache.corrupt)
        self.assertEqual(cache.entries, {})


class RequestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "place_facts_cache.json"

    def tearDown(self):
        self.temp.cleanup()

    def test_request_uses_search_grounding_and_thinking_without_json_mode(self):
        models = FakeModels([response("P1 | BRAK |")])
        PF.fetch_place_facts([place()], client=FakeClient(models), model="gemini-test",
                             cache=PF.PlaceFactsCache(self.path), now=NOW, sleep=lambda _s: None)
        config = models.calls[0]["config"]
        self.assertIsNone(config.response_mime_type)
        self.assertIsNone(config.response_schema)
        self.assertIsNotNone(config.tools[0].google_search)
        self.assertEqual(config.thinking_config.thinking_budget, 256)
        self.assertEqual(config.temperature, 0.2)
        self.assertEqual(models.calls[0]["model"], "gemini-test")

    def test_prompt_has_anti_folklore_rules_and_format(self):
        prompt = PF.build_prompt([place()])
        for phrase in ("Zakaz legend", "superlatywów", "banałów", "P1 | MIEJSCE | zdanie", "P1 | BRAK |", "Wadi Shab"):
            self.assertIn(phrase, prompt)

    def test_places_are_sent_in_batches_of_four(self):
        places = [place(f"Miejsce {index}", place_id=f"p{index}") for index in range(7)]
        models = FakeModels([response("P1 | BRAK |"), response("P1 | BRAK |")])
        stats = PF.fetch_place_facts(places, client=FakeClient(models), model="m",
                                     cache=PF.PlaceFactsCache(self.path), now=NOW, sleep=lambda _s: None)
        self.assertEqual(len(models.calls), 2)
        first, second = models.calls[0]["contents"], models.calls[1]["contents"]
        self.assertIn("P4:", first)
        self.assertNotIn("P5:", first)
        self.assertIn("P3:", second)
        self.assertNotIn("P4:", second)
        self.assertEqual(stats["searched"], 7)

    def test_known_places_are_not_searched_again(self):
        cache = PF.PlaceFactsCache(self.path)
        cache.put(PF.fact_key(place()), {"status": "brak", "fact": "", "sources": [], "fetched_at": NOW.date().isoformat()})
        models = FakeModels()
        stats = PF.fetch_place_facts([place()], client=FakeClient(models), model="m", cache=cache, now=NOW,
                                     sleep=lambda _s: None)
        self.assertEqual(models.calls, [])
        self.assertEqual(stats["cached"], 1)

    def test_thinking_rejection_is_retried_without_thinking(self):
        error = RuntimeError("thinking_budget is not supported by this model")
        error.code = 400
        models = FakeModels([response("P1 | BRAK |")], errors=[error, None])
        PF.fetch_place_facts([place()], client=FakeClient(models), model="m", cache=PF.PlaceFactsCache(self.path),
                             now=NOW, sleep=lambda _s: None)
        self.assertEqual(len(models.calls), 2)
        self.assertIsNone(models.calls[1]["config"].thinking_config)


class PromptVersionTests(unittest.TestCase):
    def test_prompt_version_is_v3_and_older_entries_are_ignored(self):
        self.assertEqual(PF.FACTS_PROMPT_VERSION, "facts_v3")
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        cache = PF.PlaceFactsCache(Path(temp.name) / "c.json")
        old_key = "facts_v1:pid:pid-1"
        cache.entries[old_key] = {"status": "brak", "fact": "", "sources": [], "fetched_at": NOW.date().isoformat(),
                                  "prompt_version": "facts_v1"}
        cache.entries[PF.fact_key(place())] = {"status": "brak", "fact": "", "sources": [],
                                               "fetched_at": NOW.date().isoformat(), "prompt_version": "facts_v1"}
        self.assertIsNone(cache.get(old_key, now=NOW))
        self.assertIsNone(cache.get(PF.fact_key(place()), now=NOW))


class ParseAndVerifyTests(unittest.TestCase):
    def test_parser_cleans_word_count_citations_and_fences(self):
        text = ("```\nP1 | MIEJSCE | Wapienny płaskowyż wznosi się ponad 1700 m n.p.m. (12 słów) [1][2]\n"
                "P2 | BRAK |\n```")
        lines = PF.parse_fact_lines(text)
        self.assertEqual([line["id"] for line in lines], ["P1", "P2"])
        self.assertEqual(lines[0]["fact"], "Wapienny płaskowyż wznosi się ponad 1700 m n.p.m.")
        self.assertEqual(lines[1]["kind"], "BRAK")

    def test_ok_line_with_supporting_source_is_kept_with_domain(self):
        text = "P1 | MIEJSCE | Wapienny płaskowyż wznosi się ponad 1700 m n.p.m. [1]\nP2 | BRAK |"
        metadata_response = response(
            text,
            supports=[support("Wapienny płaskowyż wznosi się ponad 1700 m n.p.m.", [0])],
            chunks=[chunk("unesco.org", "https://whc.unesco.org/en/list/1")],
        )
        batch = [place("Jabal Samhan", place_id="a"), place("Brak Miejsca", place_id="b")]
        results = PF.verify_lines(metadata_response, batch, fetched_at="2026-12-28", model="m")
        ok = results[PF.fact_key(batch[0])]
        self.assertEqual(ok["status"], "ok")
        self.assertEqual(ok["sources"], [{"title": "unesco.org", "uri": "https://whc.unesco.org/en/list/1"}])
        self.assertEqual(results[PF.fact_key(batch[1])]["status"], "brak")
        self.assertEqual(PF.fact_view(ok)["fact_sources"], ["unesco.org"])

    def test_ok_line_without_grounding_supports_degrades_to_brak(self):
        metadata_response = response("P1 | MIEJSCE | Wapienny płaskowyż wznosi się ponad 1700 m n.p.m.",
                                     supports=[], chunks=[chunk("unesco.org", "https://u.example")])
        result = PF.verify_lines(metadata_response, [place()], fetched_at="2026-12-28", model="m")
        entry = result[PF.fact_key(place())]
        self.assertEqual((entry["status"], entry["fact"], entry["sources"]), ("brak", "", []))

    def test_ok_line_with_empty_chunks_degrades_to_brak(self):
        metadata_response = response("P1 | MIEJSCE | Wapienny płaskowyż wznosi się ponad 1700 m n.p.m.",
                                     supports=[support("Wapienny płaskowyż wznosi się ponad 1700 m n.p.m.", [0])],
                                     chunks=[])
        result = PF.verify_lines(metadata_response, [place()], fetched_at="2026-12-28", model="m")
        self.assertEqual(result[PF.fact_key(place())]["status"], "brak")

    def test_short_ok_fact_degrades_to_brak(self):
        metadata_response = response("P1 | MIEJSCE | Krótkie.", supports=[support("Krótkie.", [0])],
                                     chunks=[chunk("x.example", "https://x.example")])
        result = PF.verify_lines(metadata_response, [place()], fetched_at="2026-12-28", model="m")
        self.assertEqual(result[PF.fact_key(place())]["status"], "brak")

    def test_support_pointing_to_missing_chunk_is_ignored(self):
        text = "P1 | MIEJSCE | Wapienny płaskowyż wznosi się ponad 1700 m n.p.m."
        metadata_response = response(text, supports=[support("Wapienny płaskowyż wznosi się ponad 1700 m n.p.m.", [5])],
                                     chunks=[chunk("x.example", "https://x.example")])
        result = PF.verify_lines(metadata_response, [place()], fetched_at="2026-12-28", model="m")
        self.assertEqual(result[PF.fact_key(place())]["status"], "brak")

    def test_offsets_of_a_support_can_match_the_line(self):
        text = "P1 | MIEJSCE | Wapienny płaskowyż wznosi się ponad 1700 m n.p.m."
        segment = SimpleNamespace(text="cokolwiek", start_index=0, end_index=len(text),)
        metadata_response = response(text, supports=[SimpleNamespace(segment=segment, grounding_chunk_indices=[0])],
                                     chunks=[chunk("unesco.org", "https://unesco.org/x")])
        result = PF.verify_lines(metadata_response, [place()], fetched_at="2026-12-28", model="m")
        self.assertEqual(result[PF.fact_key(place())]["status"], "ok")

    def test_unanswered_place_is_not_stored_as_brak(self):
        result = PF.verify_lines(response("P1 | BRAK |"), [place("A", place_id="a"), place("B", place_id="b")],
                                 fetched_at="2026-12-28", model="m")
        self.assertEqual(list(result), [PF.fact_key(place("A", place_id="a"))])


class LiveShapeRegressionTests(unittest.TestCase):
    """The shape of a real Gemini answer: UTF-8 bytes, a segment at byte 0 without start_index, two places."""

    LINE1 = "P1 | MIEJSCE | Główna sala modlitewna tego otwartego w 2009 roku meczetu mieści 3200 wiernych."
    LINE2 = ("P2 | MIEJSCE | Utworzony w 1997 roku na masywie rezerwat przyrody obejmuje obszar około "
             "4500 kilometrów kwadratowych.")
    SEG1 = "P1 | MIEJSCE | Główna sala modlitewna tego otwartego w 2009 roku meczetu mieści 3200 wiernych"
    SEG2 = ("P2 | MIEJSCE | Utworzony w 1997 roku na masywie rezerwat przyrody obejmuje obszar około "
            "4500 kilometrów kwadratowych")

    def setUp(self):
        self.text = self.LINE1 + "\n" + self.LINE2
        self.mosque = place("Wielki Meczet", place_id="mosque-1")
        self.reserve = place("Rezerwat", place_id="reserve-1")
        self.batch = [self.mosque, self.reserve]
        line1_bytes = len(self.LINE1.encode("utf-8"))
        self.seg1 = SimpleNamespace(text=self.SEG1, start_index=None, end_index=len(self.SEG1.encode("utf-8")))
        seg2_start = line1_bytes + 1
        self.seg2 = SimpleNamespace(text=self.SEG2, start_index=seg2_start,
                                    end_index=seg2_start + len(self.SEG2.encode("utf-8")))
        self.chunks = [chunk("omantourism.gov.om", "https://omantourism.gov.om/mosque"),
                       chunk("unesco.org", "https://whc.unesco.org/reserve")]

    def test_both_lines_are_ok_and_each_keeps_only_its_own_source(self):
        metadata = response(self.text, supports=[support(self.SEG1, [0]), support(self.SEG2, [1])],
                            chunks=self.chunks)
        metadata.candidates[0].grounding_metadata.grounding_supports[0].segment = self.seg1
        metadata.candidates[0].grounding_metadata.grounding_supports[1].segment = self.seg2
        results = PF.verify_lines(metadata, self.batch, fetched_at="2026-12-28", model="m")
        first = results[PF.fact_key(self.mosque)]
        second = results[PF.fact_key(self.reserve)]
        self.assertEqual(first["status"], "ok")
        self.assertEqual(second["status"], "ok")
        self.assertEqual([source["uri"] for source in first["sources"]], ["https://omantourism.gov.om/mosque"])
        self.assertEqual([source["uri"] for source in second["sources"]], ["https://whc.unesco.org/reserve"])
        self.assertTrue(first["fact"].startswith("Główna sala"))

    def test_only_the_line_without_a_supporting_source_falls_to_brak(self):
        metadata = response(self.text, supports=[support(self.SEG1, [0])], chunks=self.chunks)
        metadata.candidates[0].grounding_metadata.grounding_supports[0].segment = self.seg1
        results = PF.verify_lines(metadata, self.batch, fetched_at="2026-12-28", model="m")
        self.assertEqual(results[PF.fact_key(self.mosque)]["status"], "ok")
        self.assertEqual(results[PF.fact_key(self.reserve)]["status"], "brak")

    def test_segment_spanning_both_lines_gives_no_source_to_either(self):
        spanning = SimpleNamespace(text=self.text, start_index=0, end_index=len(self.text.encode("utf-8")))
        metadata = response(self.text, supports=[support(self.text, [0, 1])], chunks=self.chunks)
        metadata.candidates[0].grounding_metadata.grounding_supports[0].segment = spanning
        results = PF.verify_lines(metadata, self.batch, fetched_at="2026-12-28", model="m")
        self.assertEqual(results[PF.fact_key(self.mosque)]["status"], "brak")
        self.assertEqual(results[PF.fact_key(self.reserve)]["status"], "brak")

    def test_parser_reports_utf8_byte_offsets_of_each_raw_line(self):
        lines = PF.parse_fact_lines(self.text)
        self.assertEqual(lines[0]["byte_start"], 0)
        self.assertEqual(lines[0]["byte_end"], len(self.LINE1.encode("utf-8")))
        self.assertEqual(lines[1]["byte_start"], lines[0]["byte_end"] + 1)
        self.assertEqual(lines[1]["byte_end"], len(self.text.encode("utf-8")))
        self.assertEqual(lines[0]["raw"], self.LINE1)


class FactsCommercialWordsTests(unittest.TestCase):
    def test_resort_without_primary_type_or_google_rating_is_rejected(self):
        osm = {"name": "Salalah Rotana Resort", "place_id": "", "user_rating_count": None, "rating": None,
               "primary_type": ""}
        self.assertFalse(PF.is_curiosity_candidate(osm))
        self.assertFalse(PF.is_curiosity_candidate({**osm, "category": "Hotel / resort"}))

    def test_commercial_words_reject_even_with_google_data(self):
        self.assertFalse(PF.is_curiosity_candidate(place("Salalah Rotana Resort", primary="", reviews=3000, rating=4.8)))
        self.assertFalse(PF.is_curiosity_candidate(place("Coffee House", primary="", reviews=900, rating=4.9)))

    def test_whole_words_only(self):
        self.assertTrue(PF.is_curiosity_candidate(place("Barka Cliff", primary="natural_feature", reviews=120, rating=4.5)))

    def test_no_google_path_accepts_nature_but_not_marina_or_resort(self):
        osm = {"name": "Wadi Shab", "place_id": "", "user_rating_count": None, "rating": None, "primary_type": ""}
        self.assertTrue(PF.is_curiosity_candidate(osm))
        self.assertFalse(PF.is_curiosity_candidate({**osm, "name": "Wadi Resort Marina"}))
        self.assertFalse(PF.is_curiosity_candidate({**osm, "name": "Dhofar Marina"}))

    def test_picked_candidate_stored_as_custom_label_is_judged_as_its_place(self):
        """◀ ▶ stores a picked candidate as custom_label: it must keep its place_id, so the gate applies."""
        from photo_inventory import locations as L

        def stop(candidate):
            return {"stop_id": "stop_001", "lat": 23.2, "lon": 58.6, "items": ["a.jpg"], "place_label": "Sala Hotel",
                    "place_id": "main-1", "rating": 4.6, "user_rating_count": 900,
                    "primary_type": "lodging", "region": "Dhofar", "country": "Oman",
                    "candidates": [candidate], "custom_label": candidate["place_label"], "disabled": False,
                    "category": ""}

        wadi = {"place_label": "Wadi Shab", "place_id": "pid-wadi", "rating": 4.7, "user_rating_count": 600,
                "primary_type": "tourist_attraction", "distance_m": 30, "category": "", "source": "google"}
        document = {"stops": [stop(wadi)], "in_transit": []}
        places = PF.document_places(document)
        self.assertEqual(places[0]["place_id"], "pid-wadi")
        self.assertEqual(places[0]["custom_label"], "")  # a picked candidate is not a typed name
        self.assertTrue(PF.is_curiosity_candidate(places[0]))

        lodging = {**wadi, "place_label": "Sunrise Lodge", "place_id": "pid-lodge", "primary_type": "lodging"}
        places = PF.document_places({"stops": [stop(lodging)], "in_transit": []})
        self.assertFalse(PF.is_curiosity_candidate(places[0]))  # the gate is not bypassed by the pick

        typed = {"stops": [{**stop(wadi), "custom_label": "Mój punkt", "candidates": []}], "in_transit": []}
        typed_place = PF.document_places(typed)[0]
        self.assertEqual(typed_place["custom_label"], "Mój punkt")
        self.assertTrue(PF.is_curiosity_candidate(typed_place))
        self.assertEqual(L.resolve_item_location(document, "a.jpg")["place_id"], "pid-wadi")


class FailureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "place_facts_cache.json"

    def tearDown(self):
        self.temp.cleanup()

    def test_network_error_is_not_stored_and_next_run_retries(self):
        cache = PF.PlaceFactsCache(self.path)
        failing = FakeModels(errors=[ConnectionError("offline")])
        stats = PF.fetch_place_facts([place()], client=FakeClient(failing), model="m", cache=cache, now=NOW,
                                     sleep=lambda _s: None)
        self.assertEqual(stats["errors"], 1)
        self.assertIsNone(cache.get(PF.fact_key(place()), now=NOW))
        self.assertFalse(self.path.exists())
        working = FakeModels([response("P1 | BRAK |")])
        PF.fetch_place_facts([place()], client=FakeClient(working), model="m", cache=cache, now=NOW,
                             sleep=lambda _s: None)
        self.assertEqual(len(working.calls), 1)
        self.assertEqual(cache.get(PF.fact_key(place()), now=NOW)["status"], "brak")

    def test_missing_api_key_adds_a_message_and_makes_no_request(self):
        document = {"stops": [{"lat": 23.2, "lon": 58.6, "items": ["day/a1.jpg"], "place_label": "Wadi Shab",
                               "region": "Dhofar", "country": "Oman", "category": "Atrakcja turystyczna",
                               "candidates": [], "place_id": "pid-1", "rating": 4.7, "user_rating_count": 600,
                               "primary_type": "tourist_attraction", "custom_label": "", "disabled": False}],
                    "in_transit": [], "item_overrides": {}}
        with patch("photo_inventory.ai.config.load_api_key", side_effect=AiError("Brak klucza GEMINI_API_KEY.")), \
                patch("photo_inventory.ai.client.create_client") as create:
            stats = PF.prepare_place_facts(document, self.path, model="m", now=NOW)
        create.assert_not_called()
        self.assertEqual(stats["errors"], 1)
        self.assertIn("Brak klucza GEMINI_API_KEY.", stats["messages"])

    def test_prepare_is_a_no_op_when_everything_is_cached(self):
        cache = PF.PlaceFactsCache(self.path)
        cache.put(PF.fact_key(place()), {"status": "brak", "fact": "", "sources": [], "fetched_at": NOW.date().isoformat()})
        cache.save()
        document = {"stops": [{"lat": 23.2, "lon": 58.6, "items": ["day/a1.jpg"], "place_label": "Wadi Shab",
                               "region": "Tiwi, Dhofar, Oman", "country": "Oman", "category": "",
                               "candidates": [], "place_id": "pid-1", "rating": 4.7, "user_rating_count": 600,
                               "primary_type": "tourist_attraction", "custom_label": "", "disabled": False}],
                    "in_transit": [], "item_overrides": {}}
        with patch("photo_inventory.ai.client.create_client") as create:
            stats = PF.prepare_place_facts(document, self.path, model="m", now=NOW)
        create.assert_not_called()
        self.assertEqual(stats["searched"], 0)


class FactsWantedTests(unittest.TestCase):
    def test_documentary_always_searches(self):
        self.assertTrue(PF.facts_wanted("documentary", None))

    def test_personal_styles_do_not_search_during_normal_storyboarding(self):
        self.assertFalse(PF.facts_wanted("warm", None))
        self.assertFalse(PF.facts_wanted("humorous", ""))
        self.assertFalse(PF.facts_wanted("adventurous", None))

    def test_personal_style_searches_only_when_revision_asks_for_facts(self):
        self.assertTrue(PF.facts_wanted("warm", "Dodaj ciekawostki o tym miejscu"))
        self.assertTrue(PF.facts_wanted("warm", "więcej informacji o miejscu i jego historii"))
        self.assertTrue(PF.facts_wanted("humorous", "Podaj fakt o plaży"))
        self.assertFalse(PF.facts_wanted("warm", "skróć podpisy i zmień ton"))


class FactViewTests(unittest.TestCase):
    def test_domains_come_from_title_or_uri_without_www(self):
        entry = {"fact": "Fakt.", "sources": [
            {"title": "experienceoman.om", "uri": "https://redirect.example/1"},
            {"title": "Ministry page", "uri": "https://www.omantourism.gov.om/x"},
            {"title": "experienceoman.om", "uri": "https://redirect.example/2"},
        ]}
        self.assertEqual(PF.fact_view(entry), {"fact": "Fakt.", "fact_sources": ["experienceoman.om", "omantourism.gov.om"]})


class PipelinePayloadTests(unittest.TestCase):
    def test_fact_travels_only_for_non_brak_files(self):
        from photo_inventory.ai import pipeline as P

        context = {"enabled": True, "trip_summary": "", "by_item": {
            "day/a1.jpg": {"place": "Wadi Shab", "category": "Atrakcja", "region": "Dhofar", "country": "Oman",
                           "altitude_m": None, "user_disabled": False, "fact": "Wadi ma stały strumień przez cały rok."},
            "day/a2.jpg": {"place": "", "category": "", "region": "Dhofar", "country": "Oman", "altitude_m": None,
                           "user_disabled": True, "fact": "Nie wolno tego wysłać."},
        }}
        photos = [{"relative_path": "day/a1.jpg", "photo_id": "000000000001"},
                  {"relative_path": "day/a2.jpg", "photo_id": "000000000002"}]
        payload = P._gps_places_payload(context, photos)
        self.assertEqual(payload["by_photo_id"]["000000000001"]["fact"], "Wadi ma stały strumień przez cały rok.")
        self.assertEqual(payload["by_photo_id"]["000000000002"], {"user_disabled": True})
        self.assertTrue(P._gps_has_facts(payload))

    def test_context_without_facts_has_no_fact_key(self):
        from photo_inventory.ai import pipeline as P

        context = {"enabled": True, "trip_summary": "", "by_item": {
            "day/a1.jpg": {"place": "Wadi Shab", "category": "", "region": "Dhofar", "country": "Oman",
                           "altitude_m": None, "user_disabled": False}}}
        payload = P._gps_places_payload(context, [{"relative_path": "day/a1.jpg", "photo_id": "000000000001"}])
        self.assertNotIn("fact", payload["by_photo_id"]["000000000001"])
        self.assertFalse(P._gps_has_facts(payload))


if __name__ == "__main__":
    unittest.main()
