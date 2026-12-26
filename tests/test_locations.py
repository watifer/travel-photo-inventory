"""GPS location backend: EXIF/ffprobe readers, video inheritance, stops, geocoding, cache and locations.json.

Everything here is offline: HTTP is mocked, clocks and sleeps are injected, and no real key or
.env file is read. Synthetic JPEG files stand in for photos.
"""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import urllib.error
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photo_inventory import locations as L
from photo_inventory.locations import (
    GeocodeCache,
    LocationError,
    MediaItem,
    NominatimClient,
    PlaceResolver,
    build_project_locations,
    cache_key,
    google_nearby,
    group_stops,
    load_google_maps_key,
    load_project_locations,
    parse_iso6709,
    photo_gps_from_exif_ifd,
    read_photo_gps,
    refresh_project_locations,
    resolve_video_locations,
    save_project_locations,
    video_gps_from_metadata,
)

_NETWORK_PATCH = None


def setUpModule() -> None:
    """Fail loudly if any test reaches the real network: every HTTP call must go through a fake opener."""
    global _NETWORK_PATCH

    def forbidden(*_args, **_kwargs):
        raise AssertionError("test attempted a real network request")

    _NETWORK_PATCH = patch("urllib.request.urlopen", side_effect=forbidden)
    _NETWORK_PATCH.start()


def tearDownModule() -> None:
    if _NETWORK_PATCH is not None:
        _NETWORK_PATCH.stop()


SECRET = "AIzaSyTESTKEY1234567890abcdefghij"
OMAN = (23.1234, 58.5678)  # Muscat area, synthetic
FAR = (23.1234, 58.6200)  # about 5 km east


def iso(day_seconds: float) -> str:
    """Naive local ISO string for a second offset from 2026-05-01 08:00."""
    base = datetime(2026, 5, 1, 8, 0, 0).timestamp()
    return datetime.fromtimestamp(base + day_seconds).astimezone().isoformat(timespec="seconds")


class FakeResponse:
    def __init__(self, body: bytes):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> bool:
        return False


class FakeOpener:
    """Records every request. Items are response bodies (bytes) or exceptions to raise."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request, timeout=None):
        self.requests.append(request)
        item = self.responses.pop(0) if self.responses else b"{}"
        if isinstance(item, BaseException):
            raise item
        return FakeResponse(item)


def http_error(code: int, body: bytes = b"") -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid", code, "err", None, io.BytesIO(body))


def nominatim_body(name="", village="Taqah", state="Dhofar", country="Oman", category="place") -> bytes:
    return json.dumps({
        "name": name, "category": category,
        "address": {"village": village, "state": state, "country": country},
    }).encode()


def google_body(name="Wadi Shab", formatted="Wadi Shab, Tiwi, Oman", category="Atrakcja") -> bytes:
    return json.dumps({"places": [{
        "displayName": {"text": name},
        "primaryTypeDisplayName": {"text": category},
        "formattedAddress": formatted,
        "location": {"latitude": OMAN[0], "longitude": OMAN[1]},
    }]}).encode()


class ExifGpsTests(unittest.TestCase):
    def write_jpeg(self, folder: Path, name: str, gps: dict | None) -> Path:
        path = folder / name
        image = Image.new("RGB", (32, 32), (120, 130, 140))
        if gps is None:
            image.save(path, "JPEG")
        else:
            exif = Image.Exif()
            exif[0x8825] = gps
            image.save(path, "JPEG", exif=exif)
        return path

    def test_north_east_from_a_real_exif_block(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = self.write_jpeg(Path(temporary), "ne.jpg", {
                1: "N", 2: (23, 7, 24), 3: "E", 4: (58, 34, 4),
            })
            lat, lon = read_photo_gps(path)
        self.assertAlmostEqual(lat, 23 + 7 / 60 + 24 / 3600, places=4)
        self.assertAlmostEqual(lon, 58 + 34 / 60 + 4 / 3600, places=4)

    def test_south_west_are_negative(self):
        ifd = {1: "S", 2: (33, 52, 7), 3: "W", 4: (151, 12, 33)}
        lat, lon = photo_gps_from_exif_ifd(ifd)
        self.assertLess(lat, 0)
        self.assertLess(lon, 0)
        self.assertAlmostEqual(lat, -(33 + 52 / 60 + 7 / 3600), places=4)

    def test_rational_tuples_and_plain_floats_are_accepted(self):
        ifd = {1: "N", 2: ((23, 1), (7, 1), (24, 1)), 3: "E", 4: (58.0, 34.0, 4.0)}
        self.assertIsNotNone(photo_gps_from_exif_ifd(ifd))

    def test_missing_or_broken_exif_gives_none_without_crashing(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            self.assertIsNone(read_photo_gps(self.write_jpeg(folder, "plain.jpg", None)))
            broken = folder / "broken.jpg"
            broken.write_bytes(b"not an image at all")
            self.assertIsNone(read_photo_gps(broken))
            self.assertIsNone(read_photo_gps(folder / "missing.jpg"))
        self.assertIsNone(photo_gps_from_exif_ifd(None))
        self.assertIsNone(photo_gps_from_exif_ifd({1: "N", 2: (23, 7, 24)}))

    def test_null_island_nan_and_out_of_range_are_rejected(self):
        self.assertIsNone(L.valid_coordinate(0.0, 0.0))
        self.assertIsNone(L.valid_coordinate(0.0004, -0.0004))
        self.assertIsNone(L.valid_coordinate(float("nan"), 58.0))
        self.assertIsNone(L.valid_coordinate(float("inf"), 58.0))
        self.assertIsNone(L.valid_coordinate(91.0, 58.0))
        self.assertIsNone(L.valid_coordinate(23.0, 181.0))
        self.assertIsNone(L.valid_coordinate(True, 58.0))
        self.assertEqual(L.valid_coordinate(23.0, 58.0), (23.0, 58.0))
        # A degree value outside the EXIF range is also dropped by core.parse_gps.
        self.assertIsNone(photo_gps_from_exif_ifd({1: "N", 2: (95, 0, 0), 3: "E", 4: (58, 0, 0)}))


class VideoGpsTests(unittest.TestCase):
    def test_iso6709_examples(self):
        self.assertEqual(parse_iso6709("+17.0956+054.4421+012.3/"), (17.0956, 54.4421))
        self.assertEqual(parse_iso6709("-33.8688+151.2093/"), (-33.8688, 151.2093))
        self.assertIsNone(parse_iso6709("garbage"))
        self.assertIsNone(parse_iso6709(None))
        self.assertIsNone(parse_iso6709("+00.0000+000.0000/"))  # Null Island

    def test_quicktime_tag_in_format_wins(self):
        metadata = {"format": {"tags": {"com.apple.quicktime.location.ISO6709": "+17.0956+054.4421+012.3/"}}}
        self.assertEqual(video_gps_from_metadata(metadata), (17.0956, 54.4421))

    def test_generic_location_tag_in_a_stream_is_found(self):
        metadata = {"format": {"tags": {}}, "streams": [{"codec_type": "video", "tags": {"location": "-33.8688+151.2093/"}}]}
        self.assertEqual(video_gps_from_metadata(metadata), (-33.8688, 151.2093))

    def test_video_without_location_tags(self):
        self.assertIsNone(video_gps_from_metadata({"format": {"tags": {"creation_time": "2026-05-01T08:00:00Z"}}}))
        self.assertIsNone(video_gps_from_metadata({}))


class InheritanceTests(unittest.TestCase):
    def test_video_between_two_nearby_photos_inherits_their_point(self):
        items = [
            MediaItem("a.jpg", "photo", iso(0), OMAN),
            MediaItem("clip.mp4", "video", iso(200)),
            MediaItem("b.jpg", "photo", iso(400), OMAN),
        ]
        transit = resolve_video_locations(items)
        clip = items[1]
        self.assertEqual(transit, [])
        self.assertEqual(clip.coordinate, OMAN)
        self.assertEqual(clip.gps_source, "inherited")

    def test_video_far_from_any_photo_is_not_inherited(self):
        items = [
            MediaItem("a.jpg", "photo", iso(0), OMAN),
            MediaItem("clip.mp4", "video", iso(1000)),  # 1000 s gap, above the 300 s limit
        ]
        transit = resolve_video_locations(items)
        self.assertIsNone(items[1].coordinate)
        self.assertEqual([item.name for item, _point in transit], ["clip.mp4"])

    def test_drive_between_points_more_than_500m_apart_is_in_transit(self):
        items = [
            MediaItem("start.jpg", "photo", iso(0), OMAN),
            MediaItem("drive.mov", "video", iso(300)),
            MediaItem("end.jpg", "photo", iso(600), FAR),
        ]
        transit = resolve_video_locations(items)
        drive = items[1]
        self.assertIsNone(drive.coordinate, "no POI may be assigned to a transit video")
        self.assertEqual(len(transit), 1)
        item, point = transit[0]
        self.assertIs(item, drive)
        self.assertIsNotNone(point)
        self.assertTrue(OMAN[1] < point[1] < FAR[1], "transit point is between the two anchors")

    def test_video_with_gps_is_never_touched(self):
        items = [
            MediaItem("a.jpg", "photo", iso(0), OMAN),
            MediaItem("own.mp4", "video", iso(10), FAR, "video_metadata"),
        ]
        resolve_video_locations(items)
        self.assertEqual(items[1].coordinate, FAR)
        self.assertEqual(items[1].gps_source, "video_metadata")

    def test_no_geotagged_photos_leaves_video_without_gps(self):
        items = [MediaItem("clip.mp4", "video", iso(0))]
        self.assertEqual(resolve_video_locations(items), [])
        document = build_project_locations(items)
        self.assertEqual(document["items_without_gps"], ["clip.mp4"])


class StopGroupingTests(unittest.TestCase):
    def photos(self, count, start, spacing, coord=OMAN, prefix="p"):
        return [MediaItem(f"{prefix}{i:02d}.jpg", "photo", iso(start + i * spacing), coord) for i in range(count)]

    def test_twenty_photos_in_ten_minutes_at_one_place_is_one_stop(self):
        stops = group_stops(self.photos(20, 0, 30))
        self.assertEqual(len(stops), 1)
        self.assertEqual(stops[0]["photo_count"], 20)
        self.assertEqual(stops[0]["stop_id"], "stop_001")

    def test_many_photos_at_one_viewpoint_stay_one_stop(self):
        stops = group_stops(self.photos(25, 0, 36))  # 25 photos over 15 minutes
        self.assertEqual(len(stops), 1)

    def test_gap_over_thirty_minutes_starts_a_new_stop(self):
        items = self.photos(3, 0, 60) + self.photos(3, 3 * 60 + 1900, 60, prefix="q")
        stops = group_stops(items)
        self.assertEqual(len(stops), 2)
        self.assertEqual(stops[1]["stop_id"], "stop_002")

    def test_gap_of_exactly_thirty_minutes_does_not_split(self):
        items = [MediaItem("a.jpg", "photo", iso(0), OMAN), MediaItem("b.jpg", "photo", iso(1800), OMAN)]
        self.assertEqual(len(group_stops(items)), 1)

    def test_jump_over_150_metres_starts_a_new_stop(self):
        near = (OMAN[0] + 0.0005, OMAN[1])  # about 55 m north
        far = (OMAN[0] + 0.0030, OMAN[1])  # about 330 m north
        self.assertEqual(len(group_stops([
            MediaItem("a.jpg", "photo", iso(0), OMAN), MediaItem("b.jpg", "photo", iso(60), near),
        ])), 1)
        self.assertEqual(len(group_stops([
            MediaItem("a.jpg", "photo", iso(0), OMAN), MediaItem("b.jpg", "photo", iso(60), far),
        ])), 2)

    def test_stop_fields_and_video_count(self):
        items = [
            MediaItem("a.jpg", "photo", iso(0), OMAN),
            MediaItem("clip.mp4", "video", iso(120), OMAN, "inherited"),
        ]
        stop = group_stops(items)[0]
        self.assertEqual((stop["photo_count"], stop["video_count"]), (1, 1))
        self.assertEqual(stop["items"], ["a.jpg", "clip.mp4"])
        self.assertAlmostEqual(stop["lat"], OMAN[0], places=6)
        self.assertEqual(stop["start_time"], iso(0))
        self.assertEqual(stop["end_time"], iso(120))


class NominatimTests(unittest.TestCase):
    def test_user_agent_and_query_are_sent_and_no_key_appears(self):
        opener = FakeOpener([nominatim_body()])
        client = NominatimClient(opener=opener, sleep=lambda _s: None)
        place = client.reverse(*OMAN)
        request = opener.requests[0]
        self.assertEqual(request.get_header("User-agent"), "travel-photo-inventory/1.0 (local-desktop-app)")
        self.assertIn("format=jsonv2", request.full_url)
        self.assertIn("zoom=16", request.full_url)
        self.assertIn("addressdetails=1", request.full_url)
        self.assertEqual(place["region"], "Taqah, Dhofar, Oman")
        self.assertEqual(place["country"], "Oman")

    def test_live_requests_are_spaced_at_least_1_1_seconds(self):
        now = {"t": 0.0}
        sleeps: list[float] = []

        def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            now["t"] += seconds

        client = NominatimClient(
            opener=FakeOpener([nominatim_body()] * 3), sleep=fake_sleep, clock=lambda: now["t"],
        )
        client.reverse(*OMAN)
        client.reverse(*OMAN)  # immediate second call: must wait
        client.reverse(*OMAN)
        self.assertEqual(len(sleeps), 2)
        for wait in sleeps:
            self.assertGreaterEqual(wait, 1.1 - 1e-9)

    def test_budget_cap_stops_further_live_requests(self):
        opener = FakeOpener([nominatim_body()] * 5)
        client = NominatimClient(opener=opener, sleep=lambda _s: None, max_live_requests=2)
        client.reverse(*OMAN)
        client.reverse(*OMAN)
        with self.assertRaises(L.LocationBudgetExceeded):
            client.reverse(*OMAN)
        self.assertEqual(len(opener.requests), 2)

    def test_budget_exhaustion_leaves_stops_unlabelled_with_warning(self):
        cache = GeocodeCache(None)
        client = NominatimClient(opener=FakeOpener([nominatim_body()] * 5), sleep=lambda _s: None, max_live_requests=1)
        resolver = PlaceResolver(cache, nominatim=client)
        items = [MediaItem(f"p{i}.jpg", "photo", iso(i * 3600), (OMAN[0] + i * 0.01, OMAN[1])) for i in range(3)]
        document = build_project_locations(items, resolver=resolver)
        self.assertEqual(len(document["stops"]), 3)
        self.assertEqual(document["stops"][1]["place_label"], "")
        self.assertTrue(any("Limit" in warning for warning in document["warnings"]))

    def test_http_error_message_has_no_secret_and_resolution_continues(self):
        opener = FakeOpener([http_error(429, SECRET.encode())])
        client = NominatimClient(opener=opener, sleep=lambda _s: None)
        resolver = PlaceResolver(GeocodeCache(None), nominatim=client)
        place = resolver.place_for(*OMAN)
        self.assertEqual(place, {})
        self.assertTrue(resolver.warnings)
        self.assertNotIn(SECRET, " ".join(resolver.warnings))


class GoogleTests(unittest.TestCase):
    def test_request_uses_header_key_mask_without_reviews_or_prices_and_150m_circle(self):
        opener = FakeOpener([google_body()])
        place = google_nearby(OMAN[0], OMAN[1], SECRET, opener=opener)
        request = opener.requests[0]
        self.assertEqual(request.full_url, L.GOOGLE_NEARBY_URL)
        self.assertNotIn(SECRET, request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), SECRET)
        mask = request.get_header("X-goog-fieldmask")
        for forbidden in ("reviews", "editorialSummary", "priceLevel", "regularOpeningHours", "rating"):
            self.assertNotIn(forbidden, mask)
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["locationRestriction"]["circle"]["radius"], 150.0)
        self.assertEqual(body["maxResultCount"], 5)
        self.assertEqual(body["rankPreference"], "DISTANCE")
        self.assertEqual(body["languageCode"], "pl")
        self.assertEqual(place["place_label"], "Wadi Shab")
        self.assertEqual(place["country"], "Oman")
        self.assertEqual(place["region"], "Wadi Shab, Tiwi, Oman")

    def test_no_poi_within_radius_returns_none(self):
        self.assertIsNone(google_nearby(*OMAN, SECRET, opener=FakeOpener([b'{"places": []}'])))
        self.assertIsNone(google_nearby(*OMAN, SECRET, opener=FakeOpener([b"{}"])))

    def test_http_error_never_leaks_the_key(self):
        leaking = f'{{"error": {{"message": "key {SECRET} is invalid"}}}}'.encode()
        with self.assertRaises(LocationError) as caught:
            google_nearby(*OMAN, SECRET, opener=FakeOpener([http_error(403, leaking)]))
        message = str(caught.exception)
        self.assertIn("403", message)
        self.assertNotIn(SECRET, message)
        self.assertIsNone(caught.exception.__cause__)
        self.assertTrue(caught.exception.__suppress_context__)

    def test_google_failure_falls_back_to_nominatim_region_and_warns_without_key(self):
        google = FakeOpener([http_error(403, SECRET.encode())])
        nominatim = FakeOpener([nominatim_body(name="")])
        resolver = PlaceResolver(
            GeocodeCache(None),
            google_api_key=SECRET,
            google_call=lambda lat, lon: google_nearby(lat, lon, SECRET, opener=google),
            nominatim=NominatimClient(opener=nominatim, sleep=lambda _s: None),
        )
        place = resolver.place_for(*OMAN)
        self.assertEqual(place["source"], "osm")
        self.assertEqual(place["region"], "Taqah, Dhofar, Oman")
        self.assertTrue(resolver.warnings)
        self.assertNotIn(SECRET, " ".join(resolver.warnings))

    def test_google_without_poi_falls_back_to_nominatim_for_region(self):
        resolver = PlaceResolver(
            GeocodeCache(None),
            google_api_key=SECRET,
            google_call=lambda lat, lon: None,
            nominatim=NominatimClient(opener=FakeOpener([nominatim_body()]), sleep=lambda _s: None),
        )
        place = resolver.place_for(*OMAN)
        self.assertEqual(place["source"], "osm")
        self.assertEqual(place["region"], "Taqah, Dhofar, Oman")
        self.assertTrue(place["google_checked"])


class CacheTests(unittest.TestCase):
    def test_cache_key_rounds_to_four_decimals(self):
        self.assertEqual(cache_key(23.123449, 58.567851), "23.1234,58.5679")
        self.assertEqual(cache_key(-0.0, 0.0), "0.0000,0.0000")

    def test_second_lookup_reuses_cache_without_http(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "geocode_cache.json"
            opener = FakeOpener([nominatim_body(name="Fort")])
            first = PlaceResolver(GeocodeCache(path), nominatim=NominatimClient(opener=opener, sleep=lambda _s: None))
            first.place_for(*OMAN)
            first.cache.save()
            self.assertEqual(len(opener.requests), 1)

            cache = GeocodeCache(path)
            second_opener = FakeOpener([])
            second = PlaceResolver(cache, nominatim=NominatimClient(opener=second_opener, sleep=lambda _s: None))
            place = second.place_for(*OMAN)
            self.assertEqual(place["place_label"], "Fort")
            self.assertEqual(second_opener.requests, [])
            self.assertEqual(second.cache_hits, 1)

    def test_osm_entry_is_upgraded_to_google_once_a_key_is_present(self):
        cache = GeocodeCache(None)
        cache.put(cache_key(*OMAN), {
            "place_label": "", "category": "place", "region": "Taqah, Dhofar, Oman", "country": "Oman",
            "source": "osm", "cached_at": "2026-01-01T00:00:00+00:00", "google_checked": False,
        })
        google = FakeOpener([google_body()])
        resolver = PlaceResolver(
            cache, google_api_key=SECRET,
            google_call=lambda lat, lon: google_nearby(lat, lon, SECRET, opener=google),
            nominatim=NominatimClient(opener=FakeOpener([]), sleep=lambda _s: None),
        )
        place = resolver.place_for(*OMAN)
        self.assertEqual(place["source"], "google")
        self.assertEqual(place["place_label"], "Wadi Shab")
        self.assertEqual(cache.get(cache_key(*OMAN))["source"], "google")
        self.assertEqual(len(google.requests), 1)

        again = PlaceResolver(
            cache, google_api_key=SECRET,
            google_call=lambda lat, lon: self.fail("google must not be called for a cached google entry"),
            nominatim=NominatimClient(opener=FakeOpener([]), sleep=lambda _s: None),
        )
        self.assertEqual(again.place_for(*OMAN)["source"], "google")

    def test_osm_entry_without_key_is_used_as_is(self):
        cache = GeocodeCache(None)
        cache.put(cache_key(*OMAN), {"place_label": "", "region": "R", "country": "C", "source": "osm", "cached_at": "x"})
        resolver = PlaceResolver(cache, google_api_key="", google_call=lambda *_a: self.fail("no key, no call"),
                                 nominatim=NominatimClient(opener=FakeOpener([]), sleep=lambda _s: None))
        self.assertEqual(resolver.place_for(*OMAN)["region"], "R")

    def test_offline_resolver_uses_cache_only(self):
        cache = GeocodeCache(None)
        resolver = PlaceResolver(cache, google_api_key=SECRET, live=False,
                                 nominatim=NominatimClient(opener=FakeOpener([]), sleep=lambda _s: None))
        self.assertEqual(resolver.place_for(*OMAN), {})
        self.assertEqual(resolver.nominatim.live_requests, 0)

    def test_corrupt_cache_file_starts_empty_with_warning_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "geocode_cache.json"
            path.write_text("{not json", encoding="utf-8")
            cache = GeocodeCache(path)
            self.assertTrue(cache.corrupt)
            self.assertIsNone(cache.get("x"))

    def test_cache_save_is_atomic_and_readable(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data" / "geocode_cache.json"
            cache = GeocodeCache(path)
            cache.put("1.0000,2.0000", {"source": "osm", "region": "X", "cached_at": "t"})
            cache.save()
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["entries"]["1.0000,2.0000"]["region"], "X")
            self.assertEqual([p.name for p in path.parent.iterdir()], ["geocode_cache.json"])


class LocationsDocumentTests(unittest.TestCase):
    def build_items(self):
        return [
            MediaItem("IMG_0001.jpg", "photo", iso(0), OMAN),
            MediaItem("IMG_0002.jpg", "photo", iso(120), OMAN),
            MediaItem("clip.mp4", "video", iso(180)),
            MediaItem("transit.mov", "video", iso(2000)),
            MediaItem("bez-gps.jpg", "photo", iso(9000)),
        ]

    def test_document_has_the_documented_schema(self):
        document = build_project_locations(self.build_items(), now="2026-05-01T10:00:00+00:00")
        self.assertEqual(document["version"], 1)
        self.assertTrue(document["enabled"])
        self.assertEqual(document["updated_at"], "2026-05-01T10:00:00+00:00")
        self.assertEqual(document["provider_summary"], "brak")
        self.assertEqual(len(document["stops"]), 1)
        stop = document["stops"][0]
        for key in ("stop_id", "lat", "lon", "start_time", "end_time", "place_label", "category", "region",
                    "country", "source", "custom_label", "disabled", "items"):
            self.assertIn(key, stop)
        self.assertEqual(stop["custom_label"], "")
        self.assertIs(stop["disabled"], False)
        self.assertIn("clip.mp4", stop["items"])
        self.assertEqual([record["item"] for record in document["in_transit"]], ["transit.mov"])
        self.assertEqual(set(document["in_transit"][0]), {"item", "region", "country", "lat", "lon"})
        self.assertIn("bez-gps.jpg", document["items_without_gps"])

    def test_document_round_trips_through_locations_json(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary) / "project"
            project.mkdir()
            document = build_project_locations(self.build_items())
            saved = save_project_locations(project, document)
            self.assertEqual(saved.name, "locations.json")
            self.assertEqual(load_project_locations(project)["stops"], document["stops"])
            self.assertIsNone(load_project_locations(Path(temporary) / "missing"))
            (project / "locations.json").write_text('{"version": 2, "stops": []}', encoding="utf-8")
            self.assertIsNone(load_project_locations(project))

    def test_manual_custom_label_and_disabled_survive_recalculation(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            items = self.build_items()
            first = refresh_project_locations(project, items, resolver=None)
            stop_id = first["stops"][0]["stop_id"]
            saved = json.loads((project / "locations.json").read_text(encoding="utf-8"))
            saved["stops"][0]["custom_label"] = "Nasz nocleg"
            saved["stops"][0]["disabled"] = True
            (project / "locations.json").write_text(json.dumps(saved), encoding="utf-8")

            # Same photos, one extra photo next to the stop: the stop is recalculated and keeps the edits.
            extended = items + [MediaItem("IMG_0003.jpg", "photo", iso(240), OMAN)]
            second = refresh_project_locations(project, extended, resolver=None)
            self.assertEqual(second["stops"][0]["stop_id"], stop_id)
            self.assertEqual(second["stops"][0]["custom_label"], "Nasz nocleg")
            self.assertIs(second["stops"][0]["disabled"], True)

    def test_manual_edits_match_by_distance_when_items_changed(self):
        previous = {"stops": [{
            "stop_id": "stop_009", "lat": OMAN[0], "lon": OMAN[1], "items": ["old.jpg"],
            "custom_label": "Taras", "disabled": False,
        }]}
        document = build_project_locations(
            [MediaItem("new.jpg", "photo", iso(0), (OMAN[0] + 0.0003, OMAN[1]))], previous=previous,
        )
        self.assertEqual(document["stops"][0]["custom_label"], "Taras")

    def test_same_stop_id_alone_does_not_carry_manual_edits(self):
        previous = {"stops": [{"stop_id": "stop_001", "lat": 10.0, "lon": 10.0, "items": ["x.jpg"],
                               "custom_label": "Daleko", "disabled": True}]}
        document = build_project_locations(
            [MediaItem("a.jpg", "photo", iso(0), OMAN)], previous=previous,
        )
        self.assertEqual(document["stops"][0]["custom_label"], "")
        self.assertIs(document["stops"][0]["disabled"], False)

    def test_unrelated_previous_stop_is_not_carried_over(self):
        previous = {"stops": [{"stop_id": "stop_001", "lat": 10.0, "lon": 10.0, "items": ["x.jpg"],
                               "custom_label": "Daleko", "disabled": True}]}
        document = build_project_locations(
            [MediaItem("a.jpg", "photo", iso(0), OMAN)], previous=previous,
        )
        self.assertEqual(document["stops"][0]["custom_label"], "")
        self.assertIs(document["stops"][0]["disabled"], False)

    def test_full_pipeline_with_google_and_osm_reports_provider_summary(self):
        cache = GeocodeCache(None)
        resolver = PlaceResolver(
            cache,
            google_api_key=SECRET,
            google_call=lambda lat, lon: {"place_label": "Wadi Shab", "category": "Atrakcja",
                                          "region": "Tiwi, Oman", "country": "Oman"},
            nominatim=NominatimClient(opener=FakeOpener([nominatim_body()]), sleep=lambda _s: None),
        )
        document = build_project_locations(
            [MediaItem("a.jpg", "photo", iso(0), OMAN), MediaItem("b.jpg", "photo", iso(3600), FAR)],
            resolver=resolver,
        )
        self.assertEqual(document["provider_summary"], "google")
        self.assertEqual(document["stops"][0]["place_label"], "Wadi Shab")
        self.assertNotIn(SECRET, json.dumps(document))


class KeyLoadingTests(unittest.TestCase):
    def test_key_is_read_from_env_file_path_and_never_from_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = Path(temporary) / ".env"
            env.write_text(f"GOOGLE_MAPS_API_KEY={SECRET}\n", encoding="utf-8")
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(load_google_maps_key(env), SECRET)

    def test_environment_variable_is_the_fallback_and_empty_is_none(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / ".env"
            with patch.dict("os.environ", {"GOOGLE_MAPS_API_KEY": SECRET}, clear=True):
                self.assertEqual(load_google_maps_key(missing), SECRET)
            with patch.dict("os.environ", {}, clear=True):
                self.assertEqual(load_google_maps_key(missing), "")


class ProjectItemsTests(unittest.TestCase):
    def test_manifest_items_without_source_files_warn_and_do_not_crash(self):
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary) / "proj"
            project.mkdir()
            (project / "manifest.json").write_text(json.dumps({
                "source_root": str(Path(temporary) / "nie-ma-dysku"),
                "photos": [{"relative_path": "day/a.jpg", "media_type": "photo", "taken_at": iso(0)},
                           {"relative_path": "day/b.mp4", "media_type": "video", "taken_at": iso(60)}],
            }), encoding="utf-8")
            items, warnings = L.items_from_manifest(project)
        self.assertEqual([item.name for item in items], ["day/a.jpg", "day/b.mp4"])
        self.assertTrue(all(item.coordinate is None for item in items))
        self.assertTrue(warnings)

    def test_manifest_photo_with_exif_gps_and_no_video_probe_without_ffprobe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = Image.new("RGB", (16, 16))
            exif = Image.Exif()
            exif[0x8825] = {1: "N", 2: (23, 7, 24), 3: "E", 4: (58, 34, 4)}
            image.save(root / "a.jpg", "JPEG", exif=exif)
            project = root / "proj"
            project.mkdir()
            (project / "manifest.json").write_text(json.dumps({
                "source_root": str(root),
                "photos": [{"relative_path": "a.jpg", "media_type": "photo", "taken_at": iso(0)}],
            }), encoding="utf-8")
            items, _warnings = L.items_from_manifest(project)
        self.assertIsNotNone(items[0].coordinate)
        self.assertEqual(items[0].gps_source, "exif")


if __name__ == "__main__":
    unittest.main()
