"""Non-Latin place names (translate, cache, hide), facts_v3 verification, scene fact choice and the 🔍 search."""
from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from photo_inventory import locations as L
from photo_inventory.ai import place_facts as PF
from photo_inventory.ai import pipeline as P
from photo_inventory.ai import place_names as PN
from photo_inventory.ai import usage_log
from tests.test_locations_web import GpsWebBase

NOW = datetime(2026, 12, 19, tzinfo=timezone.utc)
usage_log.set_sink(lambda line: None)  # keep unit-test output clean; the console line is tested separately
ARABIC_GROVE = "عين حشير وأشجار التبلدي"
ARABIC_OMAN = "عين حشير"


def google_place(pid, name, *, lat, lon, primary, types, rating, count):
    return {"id": pid, "displayName": {"text": name}, "primaryType": primary, "types": types,
            "rating": rating, "userRatingCount": count, "location": {"latitude": lat, "longitude": lon},
            "formattedAddress": "Ayn Hashir, Oman"}


LAT, LON = 23.2, 58.6


def stop_026_stop():
    """stop_026: the Arabic grove (197 reviews, 4.6, park, ~88 m) against 'Ayn Haashir' (39 reviews, 4.3, 32 m)."""
    places = [
        google_place("pid-haashir", "Ayn Haashir", lat=LAT + 0.00029, lon=LON, primary="tourist_attraction",
                     types=["tourist_attraction"], rating=4.3, count=39),
        google_place("pid-grove", ARABIC_GROVE, lat=LAT + 0.00079, lon=LON, primary="park",
                     types=["park"], rating=4.6, count=197),
    ]
    chosen = L.choose_google_place(places, LAT, LON)
    stop = {"stop_id": "stop_026", "lat": LAT, "lon": LON, "start_time": "2026-05-01T08:00:00",
            "end_time": "2026-05-01T08:10:00", "photo_count": 1, "video_count": 0, "items": ["day/s26.jpg"],
            "altitude_m": None, "custom_label": "", "disabled": False, "source": "google", "region": "Oman",
            "country": "Oman", "category": "", "place_label": "", "candidates": []}
    stop.update(chosen)
    return stop


def document(stop):
    return {"version": L.SCHEMA_VERSION, "enabled": True, "stops": [stop], "in_transit": [], "warnings": [],
            "items_without_gps": [], "item_overrides": {}, "updated_at": "2026-05-01T10:00:00"}


def fake_translator(names):
    table = {ARABIC_GROVE: "Ayn Hashir and Tblidi Trees Grove"}
    return [table.get(name, "") for name in names]


class NameTranslationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "place_names_cache.json"

    def test_stop_026_with_translator_promotes_the_grove_and_keeps_google_metadata(self):
        stop = stop_026_stop()
        cache = L.PlaceNameCache(self.path)
        changed = L.translate_stop_names([stop], cache, fake_translator)
        self.assertEqual(changed, 1)
        top = stop["candidates"][0]
        self.assertEqual(top["place_label"], "Ayn Hashir and Tblidi Trees Grove")
        self.assertEqual(top["original_name"], ARABIC_GROVE)
        self.assertEqual((top["place_id"], top["rating"], top["user_rating_count"], top["primary_type"]),
                         ("pid-grove", 4.6, 197, "park"))
        doc = document(stop)
        info = L.resolve_item_location(doc, "day/s26.jpg")
        self.assertEqual(info["active_label"], "Ayn Hashir and Tblidi Trees Grove")
        self.assertEqual(info["place_id"], "pid-grove")
        self.assertEqual(info["user_rating_count"], 197)
        place = PF.place_for_info(info, LAT, LON)
        self.assertTrue(PF.is_curiosity_candidate(place))

    def test_without_translator_untranslated_names_never_reach_candidates_or_active_label(self):
        stop = stop_026_stop()
        info = L.resolve_item_location(document(stop), "day/s26.jpg")
        self.assertNotIn(ARABIC_GROVE, info["candidates"])
        self.assertNotIn(ARABIC_GROVE, info["active_label"])
        self.assertTrue(all(L.is_usable_label(label) for label in info["candidates"]))
        self.assertEqual(info["active_label"], "Ayn Haashir")
        self.assertTrue(all(ARABIC_OMAN not in label for label in info["candidates"]))

    def test_translation_cache_is_keyed_by_place_id_and_survives_a_reload(self):
        cache = L.PlaceNameCache(self.path)
        cache.put("pid-grove", ARABIC_GROVE, "Ayn Hashir and Tblidi Trees Grove")
        cache.save()
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8"))["version"], L.NAME_CACHE_VERSION)
        reloaded = L.PlaceNameCache(self.path)
        self.assertEqual(reloaded.get("pid-grove", "anything else"), "Ayn Hashir and Tblidi Trees Grove")
        self.assertEqual(reloaded.get("", ARABIC_GROVE), "")  # no place_id and no name key: nothing
        cache2 = L.PlaceNameCache(self.path)
        cache2.put("", ARABIC_OMAN, "Ayn Hashir")
        cache2.save()
        self.assertEqual(L.PlaceNameCache(self.path).get("", ARABIC_OMAN), "Ayn Hashir")

    def test_cache_is_not_called_again_for_a_known_name(self):
        cache = L.PlaceNameCache(self.path)
        cache.put("pid-grove", ARABIC_GROVE, "Ayn Hashir and Tblidi Trees Grove")
        calls = []
        L.translate_stop_names([stop_026_stop()], cache, lambda names: calls.append(names) or [])
        self.assertEqual(calls, [])

    def test_a_corrupt_name_cache_starts_empty(self):
        self.path.write_text("{nie json", encoding="utf-8")
        self.assertTrue(L.PlaceNameCache(self.path).corrupt)

    def test_non_latin_name_is_not_penalised_in_ranking(self):
        stop = stop_026_stop()
        self.assertEqual(stop["candidates"][0]["place_label"], ARABIC_GROVE)  # 200 m ranking keeps the grove first

    def test_gemini_name_translator_is_off_without_a_key(self):
        self.assertIsNone(PN.make_name_translator("", "model"))
        self.assertIsNone(PN.make_name_translator("key", ""))

    def test_failed_translation_leaves_names_hidden_and_never_raises(self):
        class Boom:
            class models:  # noqa: N801 - mirrors the SDK shape
                @staticmethod
                def generate_content(**_kwargs):
                    raise RuntimeError("network down")

        self.assertEqual(PN.translate_place_names([ARABIC_GROVE], client=Boom, model="m"), [""])


def _resp(text, supports=(), chunks=()):
    meta = SimpleNamespace(grounding_supports=list(supports), grounding_chunks=list(chunks))
    return SimpleNamespace(text=text, candidates=[SimpleNamespace(grounding_metadata=meta)])


def _segment(text, line_text, start_at=0):
    """A grounding support for `line_text` located by UTF-8 bytes in the whole response `text`."""
    byte_start = len(text[:text.index(line_text)].encode("utf-8"))
    return SimpleNamespace(segment=SimpleNamespace(start_index=byte_start or None,
                                                   end_index=byte_start + len(line_text.encode("utf-8")), text=line_text),
                           grounding_chunk_indices=[start_at])


def _chunk(uri, title):
    return SimpleNamespace(web=SimpleNamespace(uri=uri, title=title))


def _place(name, **extra):
    return {"name": name, "region": "Tiwi, Dhofar, Oman", "country": "Oman", "lat": LAT, "lon": LON,
            "place_id": f"pid-{name}", "rating": 4.7, "user_rating_count": 600, "primary_type": "tourist_attraction",
            "category": "", "custom_label": "", "user_disabled": False, **extra}


class FactsV3Tests(unittest.TestCase):
    def test_version_batch_and_request_config(self):
        from google.genai import types

        self.assertEqual(PF.FACTS_PROMPT_VERSION, "facts_v3")
        self.assertEqual(PF.BATCH_SIZE, 4)
        config = PF._request_config(types, 256)
        self.assertIsNone(config.response_mime_type)
        self.assertEqual(config.thinking_config.thinking_budget, 256)
        self.assertEqual(config.temperature, 0.2)
        self.assertTrue(config.tools)

    def test_polish_text_three_two_two_lines_each_with_its_own_source(self):
        lines = [
            "P1 | MIEJSCE | Żółwie zielone składają jaja na plaży w Ras al-Hadd co roku.",
            "P1 | MIEJSCE | Zatoka ma endemiczną roślinność, której nie znajdziesz w Omanie gdzie indziej.",
            "P1 | REGION | Mgły khareef zasilają rośliny tylko w sezonie letnim.",
            "P2 | MIEJSCE | Pałac sułtana Qaboosa został otwarty w 1972 roku w Mascacie.",
            "P2 | MIEJSCE | Meczet z 2001 roku mieści ponad dwadzieścia tysięcy wiernych w sali.",
            "P3 | MIEJSCE | Ruiny fortu pochodzą z czasów portugalskiej okupacji wybrzeża.",
            "P3 | REGION | Region Dhofar słynie z uprawy kadzidła od wieków.",
        ]
        text = "\n".join(lines)
        chunks = [_chunk(f"https://example.org/{i}", f"Źródło {i} ą") for i in range(7)]
        supports = [_segment(text, line.split(" | ", 2)[2], start_at=i) for i, line in enumerate(lines)]
        batch = [_place("P1 miejsce"), _place("P2 miejsce"), _place("P3 miejsce")]
        results = PF.verify_lines(_resp(text, supports, chunks), batch, fetched_at="2026-12-19", model="m")
        p1 = results[PF.fact_key(batch[0])]
        self.assertEqual(p1["status"], "ok")
        self.assertEqual([f["id"] for f in p1["facts"]], ["f1", "f2", "f3"])
        self.assertEqual([f["scope"] for f in p1["facts"]], ["place", "place", "region"])
        self.assertEqual(p1["fact"], p1["facts"][0]["text"])
        self.assertEqual(p1["sources"], p1["facts"][0]["sources"])
        self.assertEqual(p1["facts"][0]["sources"][0]["uri"], "https://example.org/0")
        self.assertEqual(p1["facts"][2]["sources"][0]["uri"], "https://example.org/2")
        self.assertEqual(len(results[PF.fact_key(batch[1])]["facts"]), 2)
        self.assertEqual(len(results[PF.fact_key(batch[2])]["facts"]), 2)
        self.assertEqual(results[PF.fact_key(batch[1])]["facts"][1]["sources"][0]["uri"], "https://example.org/4")

    def test_a_line_without_sources_is_dropped_and_the_others_stay(self):
        text = ("P1 | MIEJSCE | Pierwsze zdanie o miejscu z potwierdzonym źródłem tutaj.\n"
                "P1 | MIEJSCE | Drugie zdanie bez żadnego źródła w odpowiedzi modelu.")
        supports = [_segment(text, "Pierwsze zdanie o miejscu z potwierdzonym źródłem tutaj.", 0)]
        results = PF.verify_lines(_resp(text, supports, [_chunk("https://a.example/x", "a.example")]),
                                  [_place("X")], fetched_at="2026-12-19", model="m")
        entry = results[PF.fact_key(_place("X"))]
        self.assertEqual(entry["status"], "ok")
        self.assertEqual([f["text"] for f in entry["facts"]], ["Pierwsze zdanie o miejscu z potwierdzonym źródłem tutaj."])

    def test_region_is_refused_for_a_commercial_place(self):
        text = ("P1 | MIEJSCE | Restauracja podaje tradycyjny chleb pieczony w glinianym piecu.\n"
                "P1 | REGION | Mgły khareef zasilają rośliny tylko w sezonie letnim.")
        supports = [_segment(text, line.split(" | ", 2)[2], i) for i, line in enumerate(text.split("\n"))]
        chunks = [_chunk("https://a.example/1", "a"), _chunk("https://a.example/2", "b")]
        resto = _place("Al Bahar Restaurant", primary_type="restaurant")
        results = PF.verify_lines(_resp(text, supports, chunks), [resto], fetched_at="2026-12-19", model="m")
        self.assertEqual([f["scope"] for f in results[PF.fact_key(resto)]["facts"]], ["place"])

    def test_a_segment_spanning_two_lines_gives_no_source_to_either(self):
        line1 = "Pierwsza linia o zabytku z 1987 roku i jego architekturze."
        line2 = "Druga linia o drugim zdaniu z innym źródłem dla tego miejsca."
        text = f"P1 | MIEJSCE | {line1}\nP2 | MIEJSCE | {line2}"
        span_start = len(text[:text.index(line1)].encode("utf-8"))
        span_end = len(text[:text.index(line2) + len(line2)].encode("utf-8"))
        supports = [SimpleNamespace(segment=SimpleNamespace(start_index=span_start, end_index=span_end, text=line1 + line2),
                                    grounding_chunk_indices=[0])]
        results = PF.verify_lines(_resp(text, supports, [_chunk("https://a.example/1", "a")]),
                                  [_place("A"), _place("B")], fetched_at="2026-12-19", model="m")
        self.assertEqual(results[PF.fact_key(_place("A"))]["status"], "brak")
        self.assertEqual(results[PF.fact_key(_place("B"))]["status"], "brak")

    def test_brak_line_is_an_answer_and_a_missing_place_is_absent(self):
        text = "P1 | BRAK |"
        results = PF.verify_lines(_resp(text), [_place("A"), _place("B")], fetched_at="2026-12-19", model="m")
        self.assertEqual(results[PF.fact_key(_place("A"))], results[PF.fact_key(_place("A"))] | {"status": "brak", "facts": []})
        self.assertNotIn(PF.fact_key(_place("B")), results)

    def test_prompt_has_the_gastronomy_hint_and_no_json_mode(self):
        prompt = PF.build_prompt([_place("Al Bahar", primary_type="restaurant")])
        self.assertIn("gastronomia", prompt)
        self.assertIn("P1 | MIEJSCE | zdanie", prompt)
        self.assertIn("P1 | REGION | zdanie", prompt)
        self.assertIn("P1 | BRAK |", prompt)
        self.assertIn("Zakaz suchych statystyk", prompt)

    def test_choose_fact_rules(self):
        entry = {"facts": [{"id": "f1", "scope": "region", "text": "Region"},
                           {"id": "f2", "scope": "place", "text": "Miejsce"}]}
        self.assertEqual(PF.choose_fact(entry)["id"], "f2")  # place first
        self.assertIsNone(PF.choose_fact(entry, selected_fact_id="none"))
        self.assertEqual(PF.choose_fact(entry, selected_fact_id="f1")["id"], "f1")
        self.assertIsNone(PF.choose_fact(entry, commercial=True))  # no auto fact for commercial
        self.assertEqual(PF.choose_fact(entry, selected_fact_id="f1", commercial=True)["id"], "f1")
        region_only = {"facts": [{"id": "f1", "scope": "region", "text": "Region"}]}
        self.assertIsNone(PF.choose_fact(region_only, region_used=True))
        self.assertEqual(PF.choose_fact(region_only)["id"], "f1")
        self.assertEqual(PF.choose_fact({"fact": "Legacy", "sources": []})["text"], "Legacy")

    def test_region_fact_is_used_at_most_once_per_film(self):
        photos = [{"relative_path": "a.jpg", "photo_id": "p1"}, {"relative_path": "b.jpg", "photo_id": "p2"}]
        region = [{"id": "f1", "scope": "region", "text": "Region o przyrodzie tego obszaru."}]
        context = {"enabled": True, "trip_summary": "", "by_item": {
            "a.jpg": {"place": "A", "facts": region, "commercial": False, "selected_fact_id": None},
            "b.jpg": {"place": "B", "facts": region, "commercial": False, "selected_fact_id": None},
        }}
        payload = P._gps_places_payload(context, photos)
        self.assertEqual(payload["by_photo_id"]["p1"]["fact"], "Region o przyrodzie tego obszaru.")
        self.assertNotIn("fact", payload["by_photo_id"]["p2"])

    def test_commercial_place_gets_a_fact_only_on_an_explicit_choice(self):
        photos = [{"relative_path": "a.jpg", "photo_id": "p1"}, {"relative_path": "b.jpg", "photo_id": "p2"}]
        facts = [{"id": "f1", "scope": "place", "text": "Hotel ma tu przez lata znany ogród z palmami."}]
        context = {"enabled": True, "trip_summary": "", "by_item": {
            "a.jpg": {"place": "Resort", "facts": facts, "commercial": True, "selected_fact_id": None},
            "b.jpg": {"place": "Resort", "facts": facts, "commercial": True, "selected_fact_id": "f1"},
        }}
        payload = P._gps_places_payload(context, photos)
        self.assertNotIn("fact", payload["by_photo_id"]["p1"])
        self.assertEqual(payload["by_photo_id"]["p2"]["fact"], facts[0]["text"])


class FetchSingleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "place_facts_cache.json"

    def _client(self, *responses_or_errors):
        queue = list(responses_or_errors)

        class Models:
            calls: list = []

            def generate_content(self, **kwargs):
                self.calls.append(kwargs)
                item = queue.pop(0)
                if isinstance(item, Exception):
                    raise item
                return item

        models = Models()
        return SimpleNamespace(models=models), models

    def test_salalah_resort_and_seven_review_place_bypass_the_gate(self):
        text = "P1 | MIEJSCE | Resort leży na plaży, gdzie od dawna gniazdują zielone żółwie morskie."
        supports = [_segment(text, text.split(" | ", 2)[2], 0)]
        client, models = self._client(_resp(text, supports, [_chunk("https://a.example/z", "a.example")]))
        salalah = _place("Salalah Rotana Resort", primary_type="hotel", user_rating_count=900, rating=4.4)
        cache = PF.PlaceFactsCache(self.path)
        result = PF.fetch_single_place_facts(salalah, client=client, model="m", cache=cache, bypass_gate=True, now=NOW)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(models.calls), 1)
        self.assertTrue(models.calls[0]["config"].tools)
        cache.save()
        stored = json.loads(self.path.read_text(encoding="utf-8"))["entries"]
        self.assertTrue(any(key.startswith("facts_v3:") for key in stored))

    def test_seven_review_place_is_searched_with_bypass(self):
        text = "P1 | MIEJSCE | Mały gaj ma w sobie drzewa rosnące tylko w tym regionie kraju."
        supports = [_segment(text, text.split(" | ", 2)[2], 0)]
        client, _models = self._client(_resp(text, supports, [_chunk("https://a.example/z", "a.example")]))
        tiny = _place("Gaj", user_rating_count=7, rating=5.0)
        result = PF.fetch_single_place_facts(tiny, client=client, model="m", cache=PF.PlaceFactsCache(self.path),
                                             bypass_gate=True, now=NOW)
        self.assertEqual(result["status"], "ok")

    def test_a_network_error_stores_no_brak(self):
        client, _models = self._client(RuntimeError("timeout"))
        cache = PF.PlaceFactsCache(self.path)
        result = PF.fetch_single_place_facts(_place("Gaj"), client=client, model="m", cache=cache,
                                             bypass_gate=True, now=NOW)
        self.assertEqual(result["status"], "error")
        self.assertIsNone(cache.get(PF.fact_key(_place("Gaj")), now=NOW))

    def test_cached_brak_is_returned_without_a_call(self):
        cache = PF.PlaceFactsCache(self.path)
        cache.put(PF.fact_key(_place("Gaj")), {"status": "brak", "facts": [], "fact": "", "sources": [],
                                               "fetched_at": NOW.date().isoformat(), "model": "m"})
        client, models = self._client()
        result = PF.fetch_single_place_facts(_place("Gaj"), client=client, model="m", cache=cache, now=NOW)
        self.assertEqual(result["status"], "brak")
        self.assertEqual(models.calls, [])

    def test_gate_still_applies_without_bypass(self):
        client, models = self._client()
        result = PF.fetch_single_place_facts(_place("Gaj", user_rating_count=7), client=client, model="m",
                                             cache=PF.PlaceFactsCache(self.path), bypass_gate=False, now=NOW)
        self.assertEqual(result["status"], "gate")
        self.assertEqual(models.calls, [])


class SearchEndpointTests(GpsWebBase):
    def setUp(self):
        super().setUp()
        self.scan()
        from photo_inventory.locations import save_project_locations

        self.doc = {
            "version": L.SCHEMA_VERSION, "enabled": True, "updated_at": "2026-05-01T10:00:00",
            "provider_summary": "google", "warnings": [], "items_without_gps": [], "in_transit": [],
            "item_overrides": {"day/a2.jpg": {"custom_label": "", "disabled": True, "selected_fact_id": None}},
            "stops": [{
                "stop_id": "stop_001", "lat": 23.2, "lon": 58.6, "start_time": "2026-05-01T08:00:00",
                "end_time": "2026-05-01T08:10:00", "photo_count": 2, "video_count": 0,
                "items": ["day/a1.jpg", "day/a2.jpg"], "altitude_m": None, "place_label": "Salalah Rotana Resort",
                "category": "Hotel", "region": "Dhofar, Oman", "country": "Oman", "source": "google",
                "candidates": [], "custom_label": "", "disabled": False, "place_id": "pid-resort",
                "rating": 4.4, "user_rating_count": 900, "primary_type": "hotel",
            }],
        }
        save_project_locations(self.folder, self.doc)
        self.photo_id = next(p["photo_id"] for p in self.app._manifest(self.folder)["photos"]
                             if p["relative_path"] == "day/a1.jpg")
        self.disabled_id = next(p["photo_id"] for p in self.app._manifest(self.folder)["photos"]
                                if p["relative_path"] == "day/a2.jpg")
        self.calls = []
        patcher = patch("photo_inventory.ai.client.create_client", side_effect=self._client_factory)
        patcher.start()
        self.addCleanup(patcher.stop)
        key_patch = patch("photo_inventory.creator_web.load_api_key", return_value="test-key")
        key_patch.start()
        self.addCleanup(key_patch.stop)
        model_patch = patch("photo_inventory.ai.config.load_ai_config", return_value=SimpleNamespace(model="test-model"))
        model_patch.start()
        self.addCleanup(model_patch.stop)

    def _client_factory(self, _key):
        app = self

        class Models:
            def generate_content(self, **kwargs):
                app.calls.append(kwargs)
                text = "P1 | MIEJSCE | Resort ma palmowy ogród, który zakładano według projektu z 1998 roku."
                supports = [_segment(text, text.split(" | ", 2)[2], 0)]
                return _resp(text, supports, [_chunk("https://example.org/resort", "example.org")])

        return SimpleNamespace(models=Models())

    def test_search_returns_facts_and_writes_the_cache(self):
        result = self.app.search_location_facts(self.slug, {"photo_id": self.photo_id, "force": False})
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["facts"][0]["id"], "f1")
        self.assertEqual(result["facts"][0]["domains"], ["example.org"])
        self.assertEqual(len(self.calls), 1)
        cache = json.loads(self.app._place_facts_path().read_text(encoding="utf-8"))["entries"]
        self.assertTrue(any(key.startswith("facts_v3:pid:pid-resort") for key in cache))
        items = {item["item"]: item for item in self.app.locations_document(self.slug)["items"]}
        self.assertEqual(items["day/a1.jpg"]["fact_status"], "ok")
        self.assertTrue(items["day/a1.jpg"]["is_commercial"])

    def test_brak_file_never_calls_the_api(self):
        result = self.app.search_location_facts(self.slug, {"photo_id": self.disabled_id, "force": False})
        self.assertEqual(result["status"], "disabled")
        self.assertIn("Brak", result["message"])
        self.assertEqual(self.calls, [])

    def test_selected_fact_round_trips_and_clears_on_a_new_place(self):
        self.app.update_project_locations(self.slug, {"item": "day/a1.jpg", "selected_fact_id": "f2"})
        info = {i["item"]: i for i in self.app.locations_document(self.slug)["items"]}["day/a1.jpg"]
        self.assertEqual(info["selected_fact_id"], "f2")
        self.app.update_project_locations(self.slug, {"item": "day/a1.jpg", "selected_fact_id": "none"})
        info = {i["item"]: i for i in self.app.locations_document(self.slug)["items"]}["day/a1.jpg"]
        self.assertEqual(info["selected_fact_id"], "none")
        self.app.update_project_locations(self.slug, {"item": "day/a1.jpg", "custom_label": "Inne miejsce"})
        info = {i["item"]: i for i in self.app.locations_document(self.slug)["items"]}["day/a1.jpg"]
        self.assertIsNone(info["selected_fact_id"])


    def test_switching_candidates_keeps_or_hides_the_facts_of_the_place_on_screen(self):
        self.app.search_location_facts(self.slug, {"photo_id": self.photo_id, "force": False})  # fills the cache
        away = self.app.update_project_locations(self.slug, {"item": "day/a1.jpg", "custom_label": "Inne miejsce"})
        self.assertEqual(away["item"]["facts"], [])  # a place without a cache entry shows no source link
        self.assertEqual(away["item"]["fact_status"], "")
        back = self.app.update_project_locations(self.slug, {"item": "day/a1.jpg", "custom_label": ""})
        self.assertEqual(back["item"]["fact_status"], "ok")  # the save answer carries the cached facts again
        self.assertEqual(back["item"]["facts"][0]["domains"], ["example.org"])
        self.assertTrue(back["item"]["is_commercial"])
        self.assertEqual(len(self.calls), 1)  # switching never calls the API

    def test_cache_hit_answers_without_loading_the_key_config_or_sdk(self):
        self.app.search_location_facts(self.slug, {"photo_id": self.photo_id, "force": False})
        calls_before = len(self.calls)
        with patch("photo_inventory.creator_web.load_api_key", side_effect=AssertionError("no key lookup")), \
                patch("photo_inventory.ai.client.create_client", side_effect=AssertionError("no SDK client")), \
                patch("photo_inventory.ai.config.load_ai_config", side_effect=AssertionError("no config")):
            result = self.app.search_location_facts(self.slug, {"photo_id": self.photo_id, "force": False})
        self.assertTrue(result["from_cache"])
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["facts"][0]["id"], "f1")
        self.assertEqual(len(self.calls), calls_before)

    def test_force_searches_again_and_says_so(self):
        self.app.search_location_facts(self.slug, {"photo_id": self.photo_id, "force": False})
        result = self.app.search_location_facts(self.slug, {"photo_id": self.photo_id, "force": True})
        self.assertFalse(result["from_cache"])
        self.assertEqual(len(self.calls), 2)

    def test_brak_entry_is_answered_from_cache_too(self):
        from photo_inventory.ai import place_facts as PF
        cache = PF.PlaceFactsCache(self.app._place_facts_path())
        place = PF.place_for_info(self.app_info(), 23.2, 58.6)
        cache.put(PF.fact_key(place), {"status": "brak", "facts": [], "fact": "", "sources": [],
                                       "fetched_at": "2026-12-19", "model": "m"})
        cache.save()
        with patch("photo_inventory.creator_web.load_api_key", side_effect=AssertionError("no key lookup")):
            result = self.app.search_location_facts(self.slug, {"photo_id": self.photo_id, "force": False})
        self.assertEqual(result["status"], "brak")
        self.assertTrue(result["from_cache"])
        self.assertEqual(len(self.calls), 0)

    def app_info(self):
        from photo_inventory.locations import resolve_item_location

        return resolve_item_location(self.doc, "day/a1.jpg")


if __name__ == "__main__":
    unittest.main()
