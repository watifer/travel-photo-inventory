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
    def test_request_uses_header_key_mask_without_reviews_or_prices_and_200m_circle(self):
        opener = FakeOpener([google_body()])
        place = google_nearby(OMAN[0], OMAN[1], SECRET, opener=opener)
        request = opener.requests[0]
        self.assertEqual(request.full_url, L.GOOGLE_NEARBY_URL)
        self.assertNotIn(SECRET, request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), SECRET)
        mask = request.get_header("X-goog-fieldmask")
        for forbidden in ("reviews", "editorialSummary", "generativeSummary", "reviewSummary", "priceLevel", "regularOpeningHours"):
            self.assertNotIn(forbidden, mask)
        body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(body["locationRestriction"]["circle"]["radius"], 200.0)
        self.assertEqual(body["maxResultCount"], 10)
        self.assertEqual(body["rankPreference"], "DISTANCE")
        self.assertEqual(body["languageCode"], "en")
        self.assertEqual(place["place_label"], "Wadi Shab")
        self.assertEqual(place["country"], "Oman")
        self.assertEqual(place["region"], "Tiwi, Oman")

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


class NamingAndRankingTests(unittest.TestCase):
    """Naming rules across scripts: Latin with diacritics, CJK, Arabic, emoji and junk types."""

    LAT, LON = OMAN

    def _place(self, name, primary="", types=(), lat=None, lon=None, components=None, formatted="", kind=""):
        place = {
            "displayName": {"text": name},
            "location": {"latitude": lat if lat is not None else self.LAT,
                         "longitude": lon if lon is not None else self.LON},
            "formattedAddress": formatted,
        }
        if primary:
            place["primaryType"] = primary
        if types:
            place["types"] = list(types)
        if kind:
            place["primaryTypeDisplayName"] = {"text": kind}
        if components is not None:
            place["addressComponents"] = components
        return place

    def _choose(self, places):
        return L.choose_google_place(places, self.LAT, self.LON)

    def test_request_sends_mask_with_address_components_and_types(self):
        opener = FakeOpener([b'{"places": []}'])
        google_nearby(self.LAT, self.LON, SECRET, opener=opener)
        mask = opener.requests[0].get_header("X-goog-fieldmask")
        for wanted in ("places.primaryType", "places.types", "places.addressComponents", "places.id",
                       "places.rating", "places.userRatingCount"):
            self.assertIn(wanted, mask)
        for forbidden in ("reviews", "editorialSummary", "generativeSummary", "reviewSummary", "priceLevel", "regularOpeningHours"):
            self.assertNotIn(forbidden, mask)

    def test_address_components_give_region_and_country_for_oman_with_arabic_comma_and_plus_code(self):
        components = [
            {"longText": "Wadi Shab", "types": ["point_of_interest"]},
            {"longText": "Tiwi", "types": ["locality", "political"]},
            {"longText": "Dhofar", "types": ["administrative_area_level_1"]},
            {"longText": "عُمان", "types": ["country"]},
        ]
        chosen = self._choose([self._place("Wadi Shab", components=components,
                                           formatted="Plus Code 7H2Q+9X، Tiwi، عُمان")])
        self.assertEqual(chosen["place_label"], "Wadi Shab")
        self.assertEqual(chosen["country"], "عُمان")
        self.assertEqual(chosen["region"], "Tiwi, Dhofar, عُمان")

    def test_formatted_address_fallback_handles_arabic_comma_and_strips_plus_code(self):
        region, country = L.region_country_from_formatted("7H2Q+9X، الحمراء، مسقط، عُمان")
        self.assertEqual(country, "عُمان")
        self.assertNotIn("+", region)
        self.assertNotIn("7H2Q", region)
        self.assertNotIn("7H2Q", country)

    def test_plus_code_is_never_country(self):
        region, country = L.region_country_from_formatted("Plus Code 7H2Q+9X, Muscat")
        self.assertNotEqual(country, "7H2Q+9X")
        self.assertNotIn("+", country)
        self.assertNotEqual(country, "Plus Code 7H2Q+9X")

    def test_japan_cjk_components_are_kept_and_not_romanised_by_us(self):
        components = [
            {"longText": "富士山", "types": ["point_of_interest"]},
            {"longText": "山梨県", "types": ["administrative_area_level_1"]},
            {"longText": "日本", "types": ["country"]},
        ]
        chosen = self._choose([self._place("富士山", primary="natural_feature", types=["natural_feature"],
                                           components=components, kind="Miejsce przyrodnicze")])
        self.assertEqual(chosen["place_label"], "富士山")
        self.assertEqual(chosen["country"], "日本")
        self.assertEqual(chosen["region"], "山梨県, 日本")

    def test_finland_diacritics_are_kept_in_names_and_regions(self):
        components = [
            {"longText": "Kallioluodot", "types": ["point_of_interest"]},
            {"longText": "Hämeenlinna", "types": ["locality"]},
            {"longText": "Häme", "types": ["administrative_area_level_1"]},
            {"longText": "Suomi", "types": ["country"]},
        ]
        chosen = self._choose([self._place("Päijänne Öljy Åland", primary="lake", types=["lake"],
                                           components=components)])
        self.assertEqual(chosen["place_label"], "Päijänne Öljy Åland")
        self.assertEqual(chosen["region"], "Hämeenlinna, Häme, Suomi")

    def test_category_mapping_uses_polish_labels(self):
        expected = {
            "tourist_attraction": "Atrakcja turystyczna", "beach": "Plaża",
            "natural_feature": "Miejsce przyrodnicze", "national_park": "Park", "park": "Park",
            "garden": "Ogród", "hiking_area": "Szlak / teren spacerowy",
            "scenic_spot": "Punkt widokowy", "observation_deck": "Punkt widokowy",
            "historical_landmark": "Zabytek", "cultural_landmark": "Zabytek", "monument": "Zabytek",
            "castle": "Zabytek", "museum": "Muzeum", "resort_hotel": "Hotel / resort",
            "hotel": "Hotel / resort", "lodging": "Hotel / resort", "restaurant": "Restauracja",
            "cafe": "Kawiarnia", "bar": "Bar", "mosque": "Świątynia", "church": "Świątynia",
            "buddhist_temple": "Świątynia", "shrine": "Świątynia", "hindu_temple": "Świątynia",
            "synagogue": "Świątynia", "place_of_worship": "Świątynia",
            "marina": "Marina / port", "harbor": "Marina / port",
        }
        for primary, label in expected.items():
            self.assertEqual(L.polish_category(primary, "English display"), label, primary)

    def test_unknown_type_falls_back_to_display_name_then_cleaned_type(self):
        self.assertEqual(L.polish_category("some_new_type", "Quirky Thing"), "Quirky Thing")
        self.assertEqual(L.polish_category("some_new_type", ""), "Some new type")
        self.assertEqual(L.polish_category("", ""), "")

    def test_emoji_and_decorative_symbols_are_removed_from_names(self):
        self.assertEqual(L.clean_place_name("🏖️ Plaża Zatoka ✨"), "Plaża Zatoka")
        self.assertEqual(L.clean_place_name("★ Old Town ★"), "Old Town")
        self.assertEqual(L.clean_place_name("👨‍👩‍👧 Family Park 🎡"), "Family Park")
        self.assertEqual(L.clean_place_name("Ä Öinen Ålandia"), "Ä Öinen Ålandia")

    def test_emoji_name_from_google_is_cleaned_in_the_result(self):
        chosen = self._choose([self._place("🌅 Sunset Point 🌅", primary="scenic_spot", types=["scenic_spot"])])
        self.assertEqual(chosen["place_label"], "Sunset Point")

    def test_office_and_agency_types_never_become_the_main_label(self):
        noise = ["travel_agency", "tour_agency", "local_government_office", "government_office",
                 "real_estate_agency", "insurance_agency", "accounting", "lawyer", "atm", "bank",
                 "car_dealer", "car_repair", "auto_parts_store", "moving_company", "storage",
                 "corporate_office", "apartment_building", "condominium_complex"]
        for kind in noise:
            places = [self._place("Biuro Podróży Ex", primary=kind, types=[kind])]
            self.assertIsNone(self._choose(places), kind)

    def test_noise_is_dropped_but_a_real_place_next_to_it_wins(self):
        places = [
            self._place("Agencja Nieruchomości", primary="real_estate_agency", types=["real_estate_agency"],
                        lat=self.LAT + 0.0001),
            self._place("Fort Jaskółka", primary="historical_landmark", types=["historical_landmark"],
                        lat=self.LAT + 0.0003),
        ]
        chosen = self._choose(places)
        self.assertEqual(chosen["place_label"], "Fort Jaskółka")

    def test_technical_unit_codes_are_not_names(self):
        for code in ("TU-V01", "B12-4", "A3/12"):
            self.assertTrue(L.is_technical_code(code), code)
            self.assertIsNone(self._choose([self._place(code, primary="establishment", types=[])]), code)
        self.assertFalse(L.is_technical_code("Route66"))
        self.assertFalse(L.is_technical_code("Hotel 5"))

    def test_tourist_attraction_beats_a_nearer_bar(self):
        places = [
            self._place("Pub Pod Lipą", primary="bar", types=["bar"], lat=self.LAT + 0.0001),
            self._place("Wadi Shab", primary="tourist_attraction", types=["tourist_attraction"],
                        lat=self.LAT + 0.0010),
        ]
        chosen = self._choose(places)
        self.assertEqual(chosen["place_label"], "Wadi Shab")
        self.assertEqual(chosen["category"], "Atrakcja turystyczna")

    def test_nature_and_views_outrank_small_shops(self):
        places = [
            self._place("Corner Shop", primary="convenience_store", types=["convenience_store"],
                        lat=self.LAT + 0.0001),
            self._place("Zatoka Plaża", primary="beach", types=["beach"], lat=self.LAT + 0.0015),
        ]
        self.assertEqual(self._choose(places)["place_label"], "Zatoka Plaża")

    def test_non_latin_name_is_not_penalised_for_its_alphabet(self):
        # v4: the alphabet alone never costs points; the nearer place wins, and the UI hides it until translated.
        places = [
            self._place("富士公園", primary="park", types=["park"], lat=self.LAT + 0.0001),
            self._place("Śląski Park", primary="park", types=["park"], lat=self.LAT + 0.0002),
        ]
        self.assertEqual(self._choose(places)["place_label"], "富士公園")

    def test_single_non_latin_match_is_not_rejected(self):
        for label, primary in (("富士山", "natural_feature"), ("مسجد الشيخ", "mosque"), ("Ναός", "church")):
            chosen = self._choose([self._place(label, primary=primary, types=[primary])])
            self.assertIsNotNone(chosen, label)
            self.assertEqual(chosen["place_label"], label)

    def test_candidates_are_cleaned_unique_and_capped_at_five(self):
        places = [self._place(f"Obiekt {i} 🌟", primary="tourist_attraction", types=["tourist_attraction"],
                              lat=self.LAT + 0.0001 * (i + 1)) for i in range(7)]
        places.append(self._place("Obiekt 0 🌟", primary="tourist_attraction", types=["tourist_attraction"],
                                  lat=self.LAT + 0.0009))
        places.append(self._place("Dentysta", primary="dentist", types=["dentist"], lat=self.LAT + 0.00005))
        chosen = self._choose(places)
        candidates = chosen["candidates"]
        self.assertLessEqual(len(candidates), 5)
        self.assertEqual(len({c["place_label"] for c in candidates}), len(candidates))
        self.assertEqual(set(candidates[0].keys()), {"place_label", "category", "distance_m", "source",
                                                     "place_id", "rating", "user_rating_count", "primary_type"})
        self.assertTrue(all("🌟" not in c["place_label"] for c in candidates))
        self.assertTrue(all(c["source"] == "google" for c in candidates))
        self.assertEqual(candidates[0]["place_label"], chosen["place_label"])

    def test_candidates_are_stored_in_cache_and_document(self):
        cache = GeocodeCache(None)
        places = [
            self._place("Fort A", primary="historical_landmark", types=["historical_landmark"]),
            self._place("Plaża B", primary="beach", types=["beach"], lat=self.LAT + 0.0003),
        ]
        resolver = PlaceResolver(
            cache, google_api_key=SECRET,
            google_call=lambda lat, lon: L.choose_google_place(places, lat, lon),
            nominatim=NominatimClient(opener=FakeOpener([]), sleep=lambda _s: None),
        )
        document = build_project_locations([MediaItem("a.jpg", "photo", iso(0), OMAN)], resolver=resolver)
        stop = document["stops"][0]
        self.assertEqual(stop["place_label"], "Fort A")
        self.assertEqual([c["place_label"] for c in stop["candidates"]], ["Fort A", "Plaża B"])
        self.assertEqual(cache.get(cache_key(*OMAN))["candidates"], stop["candidates"])


class OsmNonPlaceTests(unittest.TestCase):
    def test_boundary_and_highway_never_become_place_labels(self):
        boundary = {"name": "Dhofar", "class": "boundary", "type": "administrative",
                    "address": {"state": "Dhofar", "country": "Oman"}}
        highway = {"name": "Route 31", "class": "highway", "type": "primary",
                   "address": {"village": "Taqah", "state": "Dhofar", "country": "Oman"}}
        for data, expected_region in ((boundary, "Dhofar, Oman"), (highway, "Taqah, Dhofar, Oman")):
            place = L.nominatim_place(data)
            self.assertEqual(place["place_label"], "", data["class"])
            self.assertEqual(place["category"], "", data["class"])
            self.assertEqual(place["region"], expected_region)
            self.assertEqual(place["country"], "Oman")

    def test_real_osm_place_keeps_its_name_and_type(self):
        place = L.nominatim_place({"name": "Wadi Shab", "class": "tourism", "type": "attraction",
                                   "address": {"village": "Tiwi", "state": "Ash Sharqiyah", "country": "Oman"}})
        self.assertEqual(place["place_label"], "Wadi Shab")
        self.assertEqual(place["category"], "attraction")

    def test_accept_language_and_user_agent_are_sent_with_one_and_a_bit_seconds_spacing(self):
        clock = [0.0]
        sleeps = []

        def sleep(seconds):
            sleeps.append(seconds)
            clock[0] += seconds

        opener = FakeOpener([nominatim_body(), nominatim_body()])
        client = NominatimClient(opener=opener, sleep=sleep, clock=lambda: clock[0])
        client.reverse(*OMAN)
        client.reverse(*FAR)
        url = opener.requests[0].full_url
        self.assertIn("accept-language=pl%2Cen", url)
        self.assertIn("addressdetails=1", url)
        self.assertEqual(opener.requests[0].get_header("User-agent"), NOMINATIM_UA)
        self.assertGreaterEqual(sleeps[0], 1.1)


NOMINATIM_UA = "travel-photo-inventory/1.0 (local-desktop-app)"


class AltitudeTests(unittest.TestCase):
    def _ifd(self, metres, ref=0):
        return {1: "N", 2: (23, 7, 24), 3: "E", 4: (58, 34, 4), 5: ref, 6: (metres * 10, 10)}

    def test_altitude_above_sea_level(self):
        self.assertEqual(L.photo_altitude_from_exif_ifd(self._ifd(120)), 120.0)

    def test_altitude_below_sea_level_uses_ref_one(self):
        self.assertEqual(L.photo_altitude_from_exif_ifd(self._ifd(35, ref=1)), -35.0)

    def test_out_of_range_or_missing_altitude_is_rejected(self):
        self.assertIsNone(L.photo_altitude_from_exif_ifd(self._ifd(9500)))
        self.assertIsNone(L.photo_altitude_from_exif_ifd(self._ifd(600, ref=1)))
        self.assertIsNone(L.photo_altitude_from_exif_ifd({1: "N", 2: (23, 7, 24), 3: "E", 4: (58, 34, 4)}))
        self.assertIsNone(L.photo_altitude_from_exif_ifd(None))

    def test_stop_altitude_is_median_in_whole_metres_and_none_when_missing(self):
        items = [
            MediaItem("a.jpg", "photo", iso(0), OMAN, "exif", 100.0),
            MediaItem("b.jpg", "photo", iso(60), OMAN, "exif", 120.6),
            MediaItem("c.jpg", "photo", iso(120), OMAN, "exif", 500.0),
        ]
        stop = group_stops(items)[0]
        self.assertEqual(stop["altitude_m"], 121)  # median 120.6 rounded to whole metres
        self.assertIsInstance(stop["altitude_m"], int)
        bare = group_stops([MediaItem("d.jpg", "photo", iso(0), OMAN, "exif", None)])[0]
        self.assertIsNone(bare["altitude_m"])

    def test_altitude_survives_into_locations_json(self):
        document = build_project_locations([MediaItem("a.jpg", "photo", iso(0), OMAN, "exif", -12.0)])
        self.assertEqual(document["stops"][0]["altitude_m"], -12)
        self.assertIn('"altitude_m": -12', json.dumps(document, indent=2))


class CacheVersionTests(unittest.TestCase):
    def _stale_google_entry(self):
        cache = GeocodeCache(None)
        cache.entries[cache_key(*OMAN)] = {
            "place_label": "Old Name", "category": "", "region": "Old", "country": "Oman",
            "source": "google", "cached_at": "2025-01-01T00:00:00+00:00",
        }  # no cache_version: written by an older build
        return cache

    def test_stale_entry_is_refreshed_automatically_in_live_mode(self):
        cache = self._stale_google_entry()
        calls = []

        def google_call(lat, lon):
            calls.append((lat, lon))
            return {"place_label": "New Name", "category": "Zabytek", "region": "Tiwi, Oman",
                    "country": "Oman", "candidates": []}

        resolver = PlaceResolver(cache, google_api_key=SECRET, google_call=google_call,
                                 nominatim=NominatimClient(opener=FakeOpener([]), sleep=lambda _s: None))
        place = resolver.place_for(*OMAN)
        self.assertEqual(len(calls), 1)
        self.assertEqual(place["place_label"], "New Name")
        self.assertEqual(cache.get(cache_key(*OMAN))["cache_version"], L.CACHE_VERSION)

    def test_stale_entry_without_key_is_refreshed_from_osm_in_live_mode(self):
        cache = self._stale_google_entry()
        opener = FakeOpener([nominatim_body(name="Fresh")])
        resolver = PlaceResolver(cache, google_api_key="", nominatim=NominatimClient(opener=opener, sleep=lambda _s: None))
        resolver.place_for(*OMAN)
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(cache.get(cache_key(*OMAN))["source"], "osm")

    def test_stale_entry_is_read_offline_without_any_network(self):
        cache = self._stale_google_entry()
        opener = FakeOpener([])
        resolver = PlaceResolver(cache, google_api_key=SECRET, live=False,
                                 google_call=lambda *_a: self.fail("offline must not call google"),
                                 nominatim=NominatimClient(opener=opener, sleep=lambda _s: None))
        self.assertEqual(resolver.place_for(*OMAN)["place_label"], "Old Name")
        self.assertEqual(opener.requests, [])

    def test_current_version_google_entry_is_not_refetched(self):
        cache = GeocodeCache(None)
        cache.put(cache_key(*OMAN), {"place_label": "Kept", "source": "google", "cached_at": "x"})
        resolver = PlaceResolver(cache, google_api_key=SECRET,
                                 google_call=lambda *_a: self.fail("current entry must be used"),
                                 nominatim=NominatimClient(opener=FakeOpener([]), sleep=lambda _s: None))
        self.assertEqual(resolver.place_for(*OMAN)["place_label"], "Kept")


class ProductionDefaultsTests(unittest.TestCase):
    def test_constants_match_the_agreed_contract(self):
        self.assertEqual(L.GOOGLE_LANGUAGE, "en")
        self.assertEqual(L.GOOGLE_RADIUS_M, 200.0)
        self.assertEqual(L.GOOGLE_MAX_RESULTS, 10)
        self.assertEqual(L.CACHE_VERSION, 3)
        self.assertEqual(L.MAX_CANDIDATES, 5)
        self.assertEqual(L.NOMINATIM_MAX_LIVE_REQUESTS, 40)
        self.assertNotIn("pl,en", L.GOOGLE_FIELD_MASK)


class ItemOverrideAndResolveTests(unittest.TestCase):
    """Per-file overrides, resolve_item_location and the 250 m altitude rule (offline)."""

    def _doc(self, **extra):
        stop = {
            "stop_id": "stop_001", "lat": 23.1, "lon": 58.5,
            "start_time": "2026-05-01T08:00:00", "end_time": "2026-05-01T09:00:00",
            "photo_count": 2, "video_count": 0, "items": ["day/a1.jpg", "day/a2.jpg"],
            "altitude_m": 312, "place_label": "Muzeum Narodowe", "category": "muzeum",
            "region": "Małopolska", "country": "Polska",
            "candidates": [
                {"place_label": "Muzeum Narodowe", "category": "muzeum", "distance_m": 12, "source": "google"},
                {"place_label": "Muzeum Narodowe", "category": "muzeum", "distance_m": 14, "source": "google"},
                {"place_label": "", "category": "", "distance_m": 20, "source": "google"},
                {"place_label": "Park Miejski", "category": "park", "distance_m": 80, "source": "google"},
            ],
            "custom_label": "", "disabled": False,
        }
        transit = {"item": "day/clip.mp4", "region": "Podlasie", "country": "Polska", "lat": 23.2, "lon": 58.6}
        document = {
            "version": L.SCHEMA_VERSION, "enabled": True, "updated_at": "2026-05-01T10:00:00",
            "provider_summary": "google", "warnings": [], "stops": [stop], "in_transit": [transit],
            "items_without_gps": ["day/no_gps.jpg"],
        }
        document.update(extra)
        return document

    def test_resolve_prefers_custom_then_place_then_region(self):
        doc = self._doc()
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertTrue(info["has_gps"])
        self.assertEqual(info["active_label"], "Muzeum Narodowe")
        self.assertEqual(info["region"], "Małopolska")
        doc["item_overrides"] = {"day/a1.jpg": {"custom_label": "Moje muzeum", "disabled": False}}
        self.assertEqual(L.resolve_item_location(doc, "day/a1.jpg")["active_label"], "Moje muzeum")
        self.assertEqual(L.resolve_item_location(doc, "day/a2.jpg")["active_label"], "Muzeum Narodowe")

    def test_disabled_override_gives_empty_active_label_and_keeps_candidates(self):
        doc = self._doc(item_overrides={"day/a1.jpg": {"custom_label": "Moje", "disabled": True}})
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertTrue(info["disabled"])
        self.assertEqual(info["active_label"], "")
        self.assertIn("Park Miejski", info["candidates"])
        self.assertEqual(L.resolve_item_location(doc, "day/a2.jpg")["disabled"], False)

    def test_candidates_are_deduplicated_and_never_empty(self):
        info = L.resolve_item_location(self._doc(), "day/a1.jpg")
        self.assertEqual(info["candidates"], ["Muzeum Narodowe", "Park Miejski"])

    def test_altitude_is_shared_only_from_250_metres_up(self):
        doc = self._doc()
        self.assertEqual(L.resolve_item_location(doc, "day/a1.jpg")["altitude_m"], 312)
        doc["stops"][0]["altitude_m"] = 249.9
        self.assertIsNone(L.resolve_item_location(doc, "day/a1.jpg")["altitude_m"])
        doc["stops"][0]["altitude_m"] = 250
        self.assertEqual(L.resolve_item_location(doc, "day/a1.jpg")["altitude_m"], 250.0)

    def test_file_without_gps_and_unknown_or_bad_input_resolve_to_empty_state(self):
        doc = self._doc()
        for name in ("day/no_gps.jpg", "nope.jpg", "", None):
            info = L.resolve_item_location(doc, name)
            self.assertFalse(info["has_gps"])
            self.assertEqual(info["active_label"], "")
        self.assertFalse(L.resolve_item_location(None, "day/a1.jpg")["has_gps"])
        self.assertFalse(L.resolve_item_location("junk", "day/a1.jpg")["has_gps"])

    def test_transit_clip_uses_region_as_its_label(self):
        info = L.resolve_item_location(self._doc(), "day/clip.mp4")
        self.assertTrue(info["has_gps"])
        self.assertEqual(info["active_label"], "Podlasie")
        self.assertEqual(info["candidates"], [])

    def test_old_document_without_item_overrides_is_fully_compatible(self):
        doc = self._doc()
        self.assertNotIn("item_overrides", doc)
        self.assertEqual(L.clean_item_overrides(None), {})
        self.assertEqual(L.resolve_item_location(doc, "day/a1.jpg")["active_label"], "Muzeum Narodowe")
        doc["stops"][0]["disabled"] = True  # Part 1 stop-level switch still applies without an override
        self.assertTrue(L.resolve_item_location(doc, "day/a1.jpg")["disabled"])

    def test_gps_item_names_lists_stop_and_transit_files_only(self):
        self.assertEqual(L.gps_item_names(self._doc()), ["day/a1.jpg", "day/a2.jpg", "day/clip.mp4"])
        self.assertEqual(L.gps_item_names(None), [])

    def test_update_item_override_starts_from_current_state(self):
        doc = self._doc()
        info = L.update_item_override(doc, "day/a1.jpg", disabled=True, disabled_given=True)
        self.assertTrue(info["disabled"])
        self.assertEqual(doc["item_overrides"]["day/a1.jpg"], {"custom_label": "", "disabled": True, "selected_fact_id": None})
        info = L.update_item_override(doc, "day/a1.jpg", custom_label="Nowa", label_given=True,
                                      disabled=False, disabled_given=True)
        self.assertEqual(info["active_label"], "Nowa")
        with self.assertRaises(ValueError):
            L.update_item_override(doc, "day/no_gps.jpg", custom_label="x", label_given=True)

    def test_validate_item_name_rejects_control_characters_and_overlong_names(self):
        self.assertEqual(L.validate_item_name("day/a1.jpg"), "day/a1.jpg")
        for bad in ("", "   ", "a\nb.jpg", "x" * (L.ITEM_NAME_MAX_CHARS + 1), 12):
            with self.assertRaises(ValueError):
                L.validate_item_name(bad)

    def test_rescan_keeps_overrides_only_for_files_still_in_the_project(self):
        items = [
            MediaItem("day/a1.jpg", "photo", "2026-05-01T08:00:00", (23.1, 58.5), "exif"),
            MediaItem("day/a2.jpg", "photo", "2026-05-01T08:05:00", (23.1, 58.5), "exif"),
        ]
        previous = self._doc(item_overrides={
            "day/a1.jpg": {"custom_label": "Zostaje", "disabled": False},
            "day/deleted.jpg": {"custom_label": "Znika", "disabled": True},
        })
        document = build_project_locations(items, previous=previous, now="2026-05-02T00:00:00")
        self.assertEqual(set(document["item_overrides"]), {"day/a1.jpg"})
        self.assertEqual(document["item_overrides"]["day/a1.jpg"]["custom_label"], "Zostaje")

    def test_datetime_stamps_are_read_without_timezone_shift(self):
        # The UI parses "YYYY-MM-DDTHH:MM" with a regex, never new Date(): check the same reading here.
        from datetime import datetime as dt
        stamp = "2026-05-01T08:30:00"
        parsed = dt.strptime(stamp, "%Y-%m-%dT%H:%M:%S")
        self.assertEqual((parsed.hour, parsed.minute), (8, 30))
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        block = html[html.index("// --- Miejsca z GPS"):html.index("// --- Adres w URL")]
        self.assertNotIn("new Date(", block, "GPS stamps must not go through Date()")
        self.assertIn("locationStamp(iso)", block)

    def test_duplicate_copies_locations_json_when_present(self):
        from photo_inventory.creator_web import CreatorApp
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            app = CreatorApp(root)
            source = root / "source"
            target = root / "target"
            source.mkdir()
            target.mkdir()
            (source / "locations.json").write_text(json.dumps(self._doc()), encoding="utf-8")
            manifest = {"project_id": "source", "source_root": str(root), "photos": []}
            app._copy_project_files(source, target, manifest, "target")
            self.assertEqual((target / "locations.json").read_text(encoding="utf-8"),
                             (source / "locations.json").read_text(encoding="utf-8"))
            # Without locations.json the duplicate simply has none.
            other_source, other_target = root / "s2", root / "t2"
            other_source.mkdir()
            other_target.mkdir()
            app._copy_project_files(other_source, other_target, manifest, "t2")
            self.assertFalse((other_target / "locations.json").exists())



class CandidateCleanupTests(unittest.TestCase):
    """Non-Latin noise is removed from the selector candidates; a custom label is never filtered (offline)."""

    def _doc(self, stop_extra=None, overrides=None):
        stop = {
            "stop_id": "stop_001", "lat": 23.1, "lon": 58.5,
            "start_time": "2026-05-01T08:00:00", "end_time": "2026-05-01T09:00:00",
            "photo_count": 1, "video_count": 0, "items": ["day/a1.jpg"], "altitude_m": None,
            "place_label": "", "category": "", "region": "", "country": "Oman", "candidates": [],
            "custom_label": "", "disabled": False,
        }
        stop.update(stop_extra or {})
        document = {
            "version": L.SCHEMA_VERSION, "enabled": True, "updated_at": "2026-05-01T10:00:00",
            "provider_summary": "google", "warnings": [], "stops": [stop], "in_transit": [],
            "items_without_gps": [],
        }
        if overrides is not None:
            document["item_overrides"] = overrides
        return document

    def test_arabic_only_candidates_leave_the_clean_region_as_active_label(self):
        doc = self._doc({
            "place_label": "زهور عرش الملهم", "region": "Tawi Atair, Dhofar Governorate, Oman",
            "candidates": [
                {"place_label": "صخرة تسونادي", "distance_m": 20},
                {"place_label": "محطة طوي اعتير الفرعية للكهرباء جهد 33/11 كيلوفولت TawiAtair PSS", "distance_m": 40},
            ],
        })
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertEqual(info["candidates"], ["Tawi Atair, Dhofar Governorate, Oman"])
        self.assertEqual(info["place_label"], "")
        self.assertEqual(info["active_label"], "Tawi Atair, Dhofar Governorate, Oman")
        self.assertEqual(info["region"], "Tawi Atair, Dhofar Governorate, Oman")

    def test_bilingual_label_keeps_only_the_latin_part(self):
        doc = self._doc({
            "place_label": "Iftalqoot Beach | شاطئ افتلقوت",
            "candidates": [{"place_label": "Baobab Trees أشجار التبلدي", "distance_m": 30}],
            "region": "Dhofar",
        })
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertEqual(info["place_label"], "Iftalqoot Beach")
        self.assertEqual(info["active_label"], "Iftalqoot Beach")
        self.assertEqual(info["candidates"], ["Iftalqoot Beach", "Baobab Trees"])

    def test_technical_noise_is_rejected(self):
        doc = self._doc({
            "place_label": "Muzeum Narodowe",
            "candidates": [
                {"place_label": "TawiAtair PSS", "distance_m": 10},
                {"place_label": "TU-V01", "distance_m": 12},
                {"place_label": "Stacja 33/11 kV", "distance_m": 14},
            ],
        })
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertEqual(info["candidates"], ["Muzeum Narodowe"])

    def test_candidates_are_unique_regardless_of_case(self):
        doc = self._doc({
            "place_label": "Muzeum Narodowe",
            "candidates": [{"place_label": "muzeum narodowe", "distance_m": 5}],
        })
        self.assertEqual(L.resolve_item_location(doc, "day/a1.jpg")["candidates"], ["Muzeum Narodowe"])

    def test_region_drops_non_latin_members(self):
        doc = self._doc({"place_label": "", "region": "Dhofar, ظفار", "candidates": []})
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertEqual(info["region"], "Dhofar")
        self.assertEqual(info["active_label"], "Dhofar")

    def test_custom_label_is_always_kept_as_typed(self):
        doc = self._doc(
            {"place_label": "Iftalqoot Beach | شاطئ افتلقوت", "region": "Dhofar"},
            overrides={"day/a1.jpg": {"custom_label": "زهور عرش الملهم"}},
        )
        info = L.resolve_item_location(doc, "day/a1.jpg")
        self.assertEqual(info["custom_label"], "زهور عرش الملهم")
        self.assertEqual(info["active_label"], "زهور عرش الملهم")


class PopularityRankingTests(unittest.TestCase):
    """Soft ranking within 200 m: distance and category first, popularity as a bonus, low rating a penalty."""

    LAT, LON = 23.2, 58.6
    M = 1 / 111195.0  # degrees of latitude per metre

    def _place(self, name, metres, *, primary="point_of_interest", types=None, reviews=None, rating=None, pid=None):
        place = {
            "id": pid or f"id-{name}",
            "displayName": {"text": name},
            "location": {"latitude": self.LAT + metres * self.M, "longitude": self.LON},
            "formattedAddress": "Tiwi, Dhofar, Oman",
            "primaryType": primary,
            "types": types or [primary],
        }
        if reviews is not None:
            place["userRatingCount"] = reviews
        if rating is not None:
            place["rating"] = rating
        return place

    def test_popular_attraction_beats_a_stray_point_next_to_it(self):
        places = [
            self._place("Stray Point", 40, reviews=8, rating=4.6),
            self._place("Wadi Shab", 150, primary="tourist_attraction", reviews=600, rating=4.7, pid="pid-wadi"),
        ]
        chosen = L.choose_google_place(places, self.LAT, self.LON)
        self.assertEqual(chosen["place_label"], "Wadi Shab")
        self.assertEqual(chosen["place_id"], "pid-wadi")
        self.assertEqual(chosen["user_rating_count"], 600)
        self.assertEqual(chosen["rating"], 4.7)
        self.assertEqual(chosen["primary_type"], "tourist_attraction")

    def test_a_lone_point_far_away_is_still_the_main_place(self):
        chosen = L.choose_google_place([self._place("Lonely Rock", 190, reviews=8, rating=4.2)], self.LAT, self.LON)
        self.assertEqual(chosen["place_label"], "Lonely Rock")

    def test_low_rating_is_a_small_penalty(self):
        places = [self._place("Weak", 50, reviews=600, rating=3.5), self._place("Strong", 50, reviews=600, rating=4.5)]
        self.assertEqual(L.choose_google_place(places, self.LAT, self.LON)["place_label"], "Strong")

    def test_commercial_places_get_no_popularity_bonus(self):
        places = [
            self._place("Busy Diner", 0, primary="restaurant", reviews=3000, rating=4.8),
            self._place("Quiet Spot", 0, reviews=10, rating=4.5),
        ]
        self.assertEqual(L.choose_google_place(places, self.LAT, self.LON)["place_label"], "Quiet Spot")

    def test_candidates_carry_their_metadata(self):
        places = [self._place("Wadi Shab", 10, primary="tourist_attraction", reviews=600, rating=4.7, pid="p1"),
                  self._place("Old Fort", 60, primary="castle", reviews=300, rating=4.4, pid="p2")]
        chosen = L.choose_google_place(places, self.LAT, self.LON)
        second = next(item for item in chosen["candidates"] if item["place_label"] == "Old Fort")
        self.assertEqual((second["place_id"], second["rating"], second["user_rating_count"], second["primary_type"]),
                         ("p2", 4.4, 300, "castle"))

    def test_invalid_metadata_becomes_none(self):
        place = self._place("Odd", 5, reviews=-4, rating=9.0)
        place["userRatingCount"] = True
        chosen = L.choose_google_place([place], self.LAT, self.LON)
        self.assertIsNone(chosen["rating"])
        self.assertIsNone(chosen["user_rating_count"])

    def test_old_stop_without_metadata_resolves_with_defaults(self):
        document = {"stops": [{"stop_id": "stop_001", "lat": self.LAT, "lon": self.LON, "items": ["a.jpg"],
                               "place_label": "Old Fort", "region": "Dhofar", "country": "Oman", "candidates": []}],
                    "in_transit": []}
        info = L.resolve_item_location(document, "a.jpg")
        self.assertEqual(info["active_label"], "Old Fort")
        self.assertEqual((info["place_id"], info["rating"], info["user_rating_count"], info["primary_type"]),
                         ("", None, None, ""))

    def test_active_candidate_reports_its_own_place_id(self):
        document = {"stops": [{"stop_id": "stop_001", "lat": self.LAT, "lon": self.LON, "items": ["a.jpg"],
                               "place_label": "", "region": "Dhofar", "country": "Oman",
                               "candidates": [{"place_label": "Wadi Shab", "place_id": "pid-wadi", "rating": 4.7,
                                               "user_rating_count": 600, "primary_type": "tourist_attraction",
                                               "distance_m": 10, "category": "", "source": "google"}]}],
                    "in_transit": []}
        info = L.resolve_item_location(document, "a.jpg")
        self.assertEqual(info["active_label"], "Wadi Shab")
        self.assertEqual(info["place_id"], "pid-wadi")
        self.assertEqual(info["user_rating_count"], 600)

    def test_custom_label_has_no_google_identity(self):
        document = {"stops": [{"stop_id": "stop_001", "lat": self.LAT, "lon": self.LON, "items": ["a.jpg"],
                               "place_label": "Wadi Shab", "place_id": "pid-wadi", "rating": 4.7,
                               "user_rating_count": 600, "primary_type": "tourist_attraction",
                               "region": "Dhofar", "country": "Oman", "candidates": [], "custom_label": "Mój wąwóz"}],
                    "in_transit": []}
        info = L.resolve_item_location(document, "a.jpg")
        self.assertEqual(info["active_label"], "Mój wąwóz")
        self.assertEqual(info["place_id"], "")


class RefreshMetadataTests(unittest.TestCase):
    """An old (v2) Google entry is refreshed on 'Odśwież folder', and the stop keeps the new place id."""

    def test_v2_entry_is_refreshed_and_the_stop_gets_place_id_and_rating(self):
        cache = L.GeocodeCache(None)
        key = L.cache_key(*OMAN)
        cache.entries[key] = {"source": "google", "place_label": "Old Fort", "region": "Dhofar", "country": "Oman",
                              "category": "Zabytek", "candidates": [], "google_checked": True, "cache_version": 2}
        calls = []

        def google(lat, lon):
            calls.append((lat, lon))
            return {"place_label": "Wadi Shab", "category": "Atrakcja turystyczna", "region": "Dhofar",
                    "country": "Oman", "candidates": [], "place_id": "pid-new", "rating": 4.7,
                    "user_rating_count": 600, "primary_type": "tourist_attraction"}

        resolver = L.PlaceResolver(cache, google_api_key="k", google_call=google, live=True)
        document = build_project_locations([MediaItem("a.jpg", "photo", iso(0), OMAN)], resolver=resolver)
        self.assertEqual(len(calls), 1)
        stop = document["stops"][0]
        self.assertEqual(stop["place_label"], "Wadi Shab")
        self.assertEqual((stop["place_id"], stop["rating"], stop["user_rating_count"], stop["primary_type"]),
                         ("pid-new", 4.7, 600, "tourist_attraction"))
        self.assertEqual(cache.get(key)["cache_version"], L.CACHE_VERSION)
        info = L.resolve_item_location(document, "a.jpg")
        self.assertEqual(info["place_id"], "pid-new")


class TypedVersusPickedNameTests(unittest.TestCase):
    def _document(self, custom):
        return {"stops": [{"stop_id": "stop_001", "lat": 23.2, "lon": 58.6, "items": ["a.jpg"], "place_label": "Main Fort",
                           "place_id": "main-1", "rating": 4.5, "user_rating_count": 300,
                           "primary_type": "castle", "region": "Dhofar", "country": "Oman",
                           "candidates": [{"place_label": "Wadi Shab", "place_id": "pid-wadi", "rating": 4.7,
                                           "user_rating_count": 600, "primary_type": "tourist_attraction",
                                           "distance_m": 30, "category": "", "source": "google"}],
                           "custom_label": custom, "disabled": False}], "in_transit": []}

    def test_picked_candidate_keeps_its_identity(self):
        info = L.resolve_item_location(self._document("Wadi Shab"), "a.jpg")
        self.assertEqual(info["place_id"], "pid-wadi")
        self.assertFalse(info["typed_custom"])

    def test_typed_name_has_no_google_identity(self):
        info = L.resolve_item_location(self._document("Mój punkt"), "a.jpg")
        self.assertEqual(info["active_label"], "Mój punkt")
        self.assertEqual(info["place_id"], "")
        self.assertTrue(info["typed_custom"])

if __name__ == "__main__":
    unittest.main()
