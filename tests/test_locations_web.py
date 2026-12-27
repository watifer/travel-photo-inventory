"""Creator integration for GPS place names: Settings key, privacy switch, scan, panel API.

100% offline: every map call (OpenStreetMap, Google Places) is mocked, the test .env lives in a
temporary repo root, and the process environment is cleared of GOOGLE_MAPS_API_KEY.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from photo_inventory import locations as L
from photo_inventory.creator_web import CreatorApp, create_server

KEY = "AIzaSyTESTKEY1234567890abcdefghij"
MASKED = "AIza…ghij"
TOWN = (23.1234, 58.5678)  # synthetic points, Oman-like area
FAR_TOWN = (23.2500, 58.7000)


def write_jpeg(path: Path, gps: tuple[float, float] | None, taken: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (40, 30), (110, 120, 130))
    if gps is None and taken is None:
        image.save(path, "JPEG")
        return
    exif = Image.Exif()
    if taken is not None:
        exif[0x0132] = taken  # DateTime, read by the scanner and by locations
    if gps is not None:
        lat, lon = gps
        exif[0x8825] = {
            1: "N" if lat >= 0 else "S", 2: _dms(abs(lat)),
            3: "E" if lon >= 0 else "W", 4: _dms(abs(lon)),
        }
    image.save(path, "JPEG", exif=exif)


def _dms(value: float) -> tuple[float, float, float]:
    degrees = int(value)
    minutes = int((value - degrees) * 60)
    seconds = round((value - degrees - minutes / 60) * 3600, 3)
    return (float(degrees), float(minutes), float(seconds))


def fake_region(lat: float, lon: float) -> dict:
    return {"place_label": "", "category": "", "region": "Tiwi, Oman", "country": "Oman", "candidates": []}


class GpsWebBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.photos = self.root / "photos"
        write_jpeg(self.photos / "day" / "a1.jpg", TOWN, taken="2026:05:01 08:00:00")
        write_jpeg(self.photos / "day" / "a2.jpg", TOWN, taken="2026:05:01 08:10:00")
        write_jpeg(self.photos / "day" / "b1.jpg", FAR_TOWN, taken="2026:05:01 11:00:00")
        self.app = CreatorApp(self.root)
        self.slug = "gps-trip"
        self.folder = self.app.project_root / self.slug
        self.folder.mkdir(parents=True)
        self.manifest_for(["day/a1.jpg", "day/a2.jpg", "day/b1.jpg"])

        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("GOOGLE_MAPS_API_KEY", None)

        self.reverse_calls: list[tuple[float, float]] = []

        def reverse(_client, lat, lon):
            self.reverse_calls.append((lat, lon))
            return fake_region(lat, lon)

        self.reverse_patch = patch.object(L.NominatimClient, "reverse", autospec=True, side_effect=reverse)
        self.reverse_mock = self.reverse_patch.start()
        self.addCleanup(self.reverse_patch.stop)
        self.google_patch = patch.object(L, "google_nearby", side_effect=AssertionError("google must not be called"))
        self.google_mock = self.google_patch.start()
        self.addCleanup(self.google_patch.stop)

        self.server = create_server(self.app, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.token = self.server.creator_token

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def manifest_for(self, names, *, times=None):
        photos = []
        for index, name in enumerate(names):
            taken = (times or {}).get(name, "2026-05-01T08:00:00" if index < 2 else "2026-05-01T11:00:00")
            photos.append({"photo_id": f"{index:012x}", "relative_path": name, "media_type": "photo",
                           "taken_at": taken, "preview_path": None})
        (self.folder / "manifest.json").write_text(json.dumps({
            "project_id": self.slug, "source_root": str(self.photos), "photos": photos,
        }), encoding="utf-8")

    def call(self, path, *, data=None, method=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(self.base + path, data=body, method=method or ("POST" if data is not None else "GET"))
        if body is not None:
            request.add_header("Content-Type", "application/json")
        request.add_header("X-Creator-Token", self.token)
        try:
            with urlopen(request, timeout=8) as response:
                raw = response.read()
                return response.status, json.loads(raw or b"{}"), raw
        except HTTPError as exc:
            try:
                raw = exc.read()
                return exc.code, json.loads(raw or b"{}"), raw
            finally:
                exc.close()

    def wait_job(self, job_id, timeout=20):
        deadline = time.time() + timeout
        while time.time() < deadline:
            _status, job, _r = self.call(f"/api/jobs/{job_id}")
            if job["status"] in ("done", "error"):
                return job
            time.sleep(0.05)
        self.fail("job did not finish")

    def scan(self):
        status, started, _r = self.call(f"/api/projects/{self.slug}/locations/scan", data={})
        self.assertEqual(status, 200, started)
        if started.get("skipped"):
            return started
        return self.wait_job(started["job_id"])

    def saved(self):
        return json.loads((self.folder / "locations.json").read_text(encoding="utf-8"))


class GpsSettingsKeyTests(GpsWebBase):
    def test_maps_key_is_saved_to_env_masked_and_removed_without_leaks(self):
        status, body, _r = self.call("/api/settings", data={"google_maps_api_key": KEY})
        self.assertEqual(status, 200)
        self.assertEqual(body["google_maps_key"], {"set": True, "masked": MASKED})
        self.assertNotIn(KEY, json.dumps(body))
        self.assertIn(f"GOOGLE_MAPS_API_KEY={KEY}", (self.root / ".env").read_text(encoding="utf-8"))
        self.assertFalse((self.root / "config.yaml").exists(), "the key must never go to config.yaml")

        status, settings, raw = self.call("/api/settings")
        self.assertEqual(settings["google_maps_key"], {"set": True, "masked": MASKED})
        self.assertNotIn(KEY.encode(), raw)

        status, cleared, _r = self.call("/api/settings", data={"clear_provider_key": "google_maps"})
        self.assertEqual(cleared["google_maps_key"], {"set": False, "masked": None})
        self.assertNotIn("GOOGLE_MAPS_API_KEY", (self.root / ".env").read_text(encoding="utf-8"))

    def test_bad_key_format_is_rejected_and_not_echoed(self):
        bad = "AIza bad key with spaces 123"
        status, body, raw = self.call("/api/settings", data={"google_maps_api_key": bad})
        self.assertEqual(status, 400)
        self.assertNotIn(b"AIza", raw)
        self.assertFalse((self.root / ".env").exists())

    def test_status_text_for_unset_key(self):
        status, body, _r = self.call("/api/settings")
        self.assertEqual(body["google_maps_key"], {"set": False, "masked": None})


class GpsPrivacyAndScanTests(GpsWebBase):
    def test_scan_writes_locations_json_and_get_returns_it(self):
        job = self.scan()
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["result"]["status"], "ok")
        self.assertEqual(job["result"]["provider_summary"], "osm")
        self.assertTrue((self.folder / "locations.json").is_file())

        _status, body, _r = self.call(f"/api/projects/{self.slug}/locations")
        self.assertTrue(body["use_gps_locations"])
        self.assertEqual(body["locations"]["version"], 1)
        self.assertEqual(len(body["locations"]["stops"]), 2)  # 3 h gap between the two places
        first = body["locations"]["stops"][0]
        self.assertEqual(first["stop_id"], "stop_001")
        self.assertEqual(first["photo_count"], 2)
        self.assertEqual(first["region"], "Tiwi, Oman")
        self.assertEqual(len(self.reverse_calls), 2)

    def test_privacy_off_never_calls_geocoders_and_marks_saved_file_disabled(self):
        self.scan()
        self.reverse_mock.reset_mock()
        self.reverse_calls.clear()
        self.app.save_project_state(self.slug, {"use_gps_locations": False})
        _status, body, _r = self.call(f"/api/projects/{self.slug}/locations")
        self.assertFalse(body["use_gps_locations"])
        self.assertIs(self.saved()["enabled"], False)
        self.assertEqual(len(self.saved()["stops"]), 2, "data is kept for a later re-enable")

        started = self.scan()
        self.assertTrue(started["skipped"])
        self.assertIsNone(started["job_id"])
        self.assertEqual(self.reverse_calls, [])
        self.google_mock.assert_not_called()

    def test_privacy_off_without_saved_file_creates_nothing(self):
        self.app.save_project_state(self.slug, {"use_gps_locations": False})
        self.assertTrue(self.scan()["skipped"])
        self.assertEqual(self.reverse_calls, [])
        self.assertFalse((self.folder / "locations.json").exists())

    def test_use_gps_locations_defaults_to_true_for_older_projects(self):
        self.assertIs(self.app._state(self.folder)["use_gps_locations"], True)

    def test_patch_saves_custom_label_and_disabled_and_rescan_keeps_them(self):
        self.scan()
        first_id = self.saved()["stops"][0]["stop_id"]
        status, doc, _r = self.call(f"/api/projects/{self.slug}/locations", method="PATCH",
                                    data={"stops": [{"stop_id": first_id, "custom_label": "  Moja   plaża ",
                                                     "disabled": True}]})
        self.assertEqual(status, 200)
        stop = next(s for s in doc["stops"] if s["stop_id"] == first_id)
        self.assertEqual(stop["custom_label"], "Moja plaża")
        self.assertIs(stop["disabled"], True)

        self.scan()  # re-scan must not lose the user's edits
        again = next(s for s in self.saved()["stops"] if s["stop_id"] == first_id)
        self.assertEqual(again["custom_label"], "Moja plaża")
        self.assertIs(again["disabled"], True)

    def test_patch_can_set_enabled_and_clear_custom_label(self):
        self.scan()
        first_id = self.saved()["stops"][0]["stop_id"]
        self.call(f"/api/projects/{self.slug}/locations", method="PATCH",
                  data={"enabled": False, "stops": [{"stop_id": first_id, "custom_label": "X"}]})
        self.assertIs(self.saved()["enabled"], False)
        self.call(f"/api/projects/{self.slug}/locations", method="PATCH",
                  data={"stops": [{"stop_id": first_id, "custom_label": ""}]})
        self.assertEqual(self.saved()["stops"][0]["custom_label"], "")

    def test_patch_rejects_unknown_stop_control_characters_and_bad_types(self):
        self.scan()
        first_id = self.saved()["stops"][0]["stop_id"]
        cases = [
            {"stops": [{"stop_id": "stop_999", "custom_label": "A"}]},
            {"stops": [{"stop_id": first_id, "custom_label": "bad\x00name"}]},
            {"stops": [{"stop_id": first_id, "custom_label": "x" * 121}]},
            {"stops": [{"stop_id": first_id, "disabled": "yes"}]},
            {"enabled": "no"},
        ]
        for payload in cases:
            status, body, _r = self.call(f"/api/projects/{self.slug}/locations", method="PATCH", data=payload)
            self.assertEqual(status, 400, payload)
            self.assertIn("error", body)

    def test_patch_without_locations_file_is_a_clear_error_and_get_is_empty(self):
        status, body, _r = self.call(f"/api/projects/{self.slug}/locations")
        self.assertEqual(status, 200)
        self.assertIsNone(body["locations"])
        status, body, _r = self.call(f"/api/projects/{self.slug}/locations", method="PATCH",
                                     data={"stops": [{"stop_id": "stop_001", "custom_label": "A"}]})
        self.assertEqual(status, 400)
        self.assertIn("rozpoznanych miejsc", body["error"])

    def test_project_without_gps_photos_gives_an_empty_document_without_errors(self):
        write_jpeg(self.photos / "day" / "plain.jpg", None)
        self.manifest_for(["day/plain.jpg"])
        job = self.scan()
        self.assertEqual(job["result"]["status"], "ok")
        _status, body, _r = self.call(f"/api/projects/{self.slug}/locations")
        self.assertEqual(body["locations"]["stops"], [])
        self.assertEqual(body["locations"]["items_without_gps"], ["day/plain.jpg"])
        self.assertEqual(self.reverse_calls, [])

    def test_google_key_is_used_when_present_and_never_written_to_locations(self):
        (self.root / ".env").write_text(f"GOOGLE_MAPS_API_KEY={KEY}\n", encoding="utf-8")
        self.google_patch.stop()
        google = patch.object(L, "google_nearby", return_value={
            "place_label": "Wadi Shab", "category": "Atrakcja turystyczna",
            "region": "Tiwi, Oman", "country": "Oman",
            "candidates": [{"place_label": "Wadi Shab", "category": "Atrakcja turystyczna",
                            "distance_m": 12, "source": "google"}],
        })
        google_mock = google.start()
        self.addCleanup(google.stop)
        job = self.scan()
        self.assertEqual(job["result"]["provider_summary"], "google")
        self.assertTrue(google_mock.called)
        _status, body, raw = self.call(f"/api/projects/{self.slug}/locations")
        self.assertNotIn(KEY.encode(), raw)
        self.assertNotIn(KEY, (self.folder / "locations.json").read_text(encoding="utf-8"))
        self.assertEqual(body["locations"]["stops"][0]["place_label"], "Wadi Shab")

    def test_network_failure_is_a_warning_and_the_stops_are_still_saved(self):
        self.reverse_mock.side_effect = L.LocationError("OpenStreetMap jest niedostępny (URLError).")
        job = self.scan()
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["result"]["status"], "ok")
        document = self.saved()
        self.assertEqual(len(document["stops"]), 2)
        self.assertTrue(any("niedostępny" in warning for warning in document["warnings"]))

    def test_gps_step_errors_come_back_as_status_not_as_exceptions(self):
        with patch.object(L, "build_project_locations", side_effect=RuntimeError("boom")):
            result = self.app._run_locations_refresh(self.folder)
        self.assertEqual(result["status"], "error")
        self.assertIn("Nie udało się rozpoznać miejsc z GPS", result["message"])

    def test_missing_source_folder_is_a_warning_not_a_crash(self):
        self.manifest_for(["day/a1.jpg"])
        manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        manifest["source_root"] = str(self.root / "gone")
        (self.folder / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        job = self.scan()
        self.assertEqual(job["result"]["status"], "ok")
        self.assertTrue(any("Brak pliku" in w for w in self.saved()["warnings"]))

    def test_patch_on_unknown_action_is_404(self):
        status, _body, _r = self.call(f"/api/projects/{self.slug}/other", method="PATCH", data={})
        self.assertEqual(status, 404)

    def test_creating_a_project_runs_the_gps_step_after_the_photo_scan(self):
        status, started, _r = self.call("/api/projects", data={
            "source_dir": str(self.photos), "project_name": "GPS z kreatora", "use_gps_locations": True,
        })
        self.assertEqual(status, 200, started)
        job = self.wait_job(started["job_id"], timeout=60)
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["result"]["locations"]["status"], "ok")
        document = json.loads((self.app.project_root / started["project_id"] / "locations.json").read_text(encoding="utf-8"))
        self.assertEqual(document["version"], 1)
        self.assertGreaterEqual(len(document["stops"]), 1)


class GpsUiPresenceTests(unittest.TestCase):
    def test_gps_controls_are_in_the_creator_page(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        for needle in (
            'id="googleMapsKey"', 'type="password"', 'id="clearGoogleMapsKey"', 'id="googleMapsKeyStatus"',
            'id="useGpsLocations"', "Rozpoznaj nazwy miejsc z GPS",
            "Wysyła wyłącznie współrzędne przystanków do OpenStreetMap / Google Maps. Zdjęcia nigdy nie opuszczają komputera.",
            'id="locationsPanel"', 'id="locationsScanBtn"', 'id="locationsSummary"', "Miejsca z GPS:",
            "Opcjonalny klucz Google Places API (New)",
            "Bez klucza Google używany jest OpenStreetMap",
        ):
            self.assertIn(needle, html)
        self.assertNotIn("<script src=", html, "scripts stay inline")

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_inline_scripts_pass_node_syntax_check(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        start = html.index("<script>") + len("<script>")
        end = html.index("</script>", start)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as handle:
            handle.write(html[start:end])
            path = handle.name
        try:
            result = subprocess.run(["node", "--check", path], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
        finally:
            os.unlink(path)



class _FakeModels:
    def __init__(self, text=None, error=None):
        self.text = text
        self.error = error
        self.calls: list[dict] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.text)


class _FakeClient:
    def __init__(self, models: _FakeModels):
        self.models = models


SCENE_CAPTIONS = ["Stare podpisy", "Drugi podpis", ""]
FAKE_REPLY = '{"caption": "W Muzeum Narodowym jest spokojnie."}'


class GpsPerFileAndRewriteTests(GpsWebBase):
    """Per-file place state (PATCH -> GET like a reload) and the one-scene caption rewrite (mocked Gemini)."""

    def setUp(self):
        super().setUp()
        self.scan()
        self.write_storyboard()
        key_patch = patch("photo_inventory.creator_web.load_api_key", return_value=KEY)
        self.key_mock = key_patch.start()
        self.addCleanup(key_patch.stop)
        config_patch = patch("photo_inventory.ai.config.load_ai_config", return_value=SimpleNamespace(model="gemini-test"))
        config_patch.start()
        self.addCleanup(config_patch.stop)
        self.models = _FakeModels(text=FAKE_REPLY)
        client_patch = patch("photo_inventory.ai.location_rewrite.create_client", return_value=_FakeClient(self.models))
        self.client_mock = client_patch.start()
        self.addCleanup(client_patch.stop)

    def write_storyboard(self, captions=None, scene_types=("photo", "photo", "photo")):
        captions = captions or SCENE_CAPTIONS
        photo_ids = ["000000000000", "000000000001", "000000000002"]
        scenes = []
        for index, kind in enumerate(scene_types):
            if kind == "title_card":
                scenes.append({"scene_type": "title_card", "photo_id": None, "caption": "Rozdział",
                               "duration_s": 2.5, "facts_used": [], "uncertain": False})
            else:
                scenes.append({"scene_type": "photo", "photo_id": photo_ids[index], "caption": captions[index],
                               "duration_s": 4.0, "facts_used": [], "uncertain": False})
        (self.folder / "storyboard.json").write_text(json.dumps({"title": "Test", "scenes": scenes}), encoding="utf-8")

    def stored_scenes(self):
        return json.loads((self.folder / "storyboard.json").read_text(encoding="utf-8"))["scenes"]

    def rewrite(self, index, body):
        return self.call(f"/api/projects/{self.slug}/scenes/{index}/rewrite-location", data=body)

    def base_body(self, **extra):
        body = {"item": "day/a1.jpg", "place_label": "Muzeum Narodowe", "disabled": False,
                "caption": "Stare podpisy", "category": "muzeum", "region": "Tiwi, Oman", "altitude_m": None}
        body.update(extra)
        return body

    def prompt(self):
        return self.models.calls[-1]["contents"]

    # --- per-file state survives a reload ---------------------------------------------------

    def test_patch_then_get_after_reload_shows_the_same_place(self):
        status, body, _raw = self.call(f"/api/projects/{self.slug}/locations",
                                       data={"item": "day/a1.jpg", "custom_label": "Zamek", "disabled": False},
                                       method="PATCH")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["item"]["active_label"], "Zamek")
        self.assertIn("locations", body)
        status, doc, _raw = self.call(f"/api/projects/{self.slug}/locations")  # the "F5" request
        self.assertEqual(status, 200)
        items = {entry["item"]: entry for entry in doc["items"]}
        self.assertEqual(set(items), {"day/a1.jpg", "day/a2.jpg", "day/b1.jpg"})
        self.assertEqual(items["day/a1.jpg"]["active_label"], "Zamek")
        self.assertEqual(items["day/a2.jpg"]["active_label"], items["day/a2.jpg"]["place_label"] or items["day/a2.jpg"]["region"])
        self.assertEqual(self.saved()["item_overrides"]["day/a1.jpg"]["custom_label"], "Zamek")

    def test_disabling_one_file_is_saved_and_other_files_stay_on(self):
        self.call(f"/api/projects/{self.slug}/locations", data={"item": "day/b1.jpg", "disabled": True}, method="PATCH")
        _s, doc, _r = self.call(f"/api/projects/{self.slug}/locations")
        items = {entry["item"]: entry for entry in doc["items"]}
        self.assertTrue(items["day/b1.jpg"]["disabled"])
        self.assertEqual(items["day/b1.jpg"]["active_label"], "")
        self.assertFalse(items["day/a1.jpg"]["disabled"])

    def test_item_patch_validation_is_a_clean_400(self):
        base = f"/api/projects/{self.slug}/locations"
        cases = [
            {"item": "nie-ma.jpg", "disabled": True},                       # not in the project's places
            {"item": "day/a1.jpg", "custom_label": "A\u0001B"},             # control character
            {"item": "day/a1.jpg", "custom_label": "x" * 121},             # over 120 characters
            {"item": "day/a1.jpg", "disabled": "tak"},                      # not a bool
            {"item": "y" * 501, "disabled": True},                         # file name too long
            {"item": "", "disabled": True},
        ]
        for body in cases:
            status, response, raw = self.call(base, data=body, method="PATCH")
            self.assertEqual(status, 400, body)
            self.assertIn("error", response)
        self.assertEqual(self.saved().get("item_overrides", {}), {})  # nothing was written by the bad requests

    def test_patch_leaves_no_temporary_files_and_rescan_keeps_the_override(self):
        self.call(f"/api/projects/{self.slug}/locations", data={"item": "day/a1.jpg", "custom_label": "Trwałe"}, method="PATCH")
        self.assertEqual([p.name for p in self.folder.iterdir() if p.name.endswith(".tmp")], [])
        self.scan()
        _s, doc, _r = self.call(f"/api/projects/{self.slug}/locations")
        items = {entry["item"]: entry for entry in doc["items"]}
        self.assertEqual(items["day/a1.jpg"]["active_label"], "Trwałe")

    def test_get_items_lists_only_files_with_gps(self):
        write_jpeg(self.photos / "day" / "plain.jpg", None, taken="2026:05:01 09:00:00")
        self.manifest_for(["day/a1.jpg", "day/a2.jpg", "day/b1.jpg", "day/plain.jpg"])
        self.scan()
        _s, doc, _r = self.call(f"/api/projects/{self.slug}/locations")
        names = [entry["item"] for entry in doc["items"]]
        self.assertNotIn("day/plain.jpg", names)
        self.assertIn("day/plain.jpg", doc["locations"]["items_without_gps"])
        self.assertTrue(all(entry["has_gps"] for entry in doc["items"]))

    # --- rewrite-location --------------------------------------------------------------------

    def test_name_case_rewrites_only_this_scene_with_one_request(self):
        status, body, _raw = self.rewrite(0, self.base_body())
        self.assertEqual(status, 200, body)
        self.assertEqual(body["caption"], "W Muzeum Narodowym jest spokojnie.")
        scenes = self.stored_scenes()
        self.assertEqual(scenes[0]["caption"], "W Muzeum Narodowym jest spokojnie.")
        self.assertEqual(scenes[1]["caption"], "Drugi podpis")  # other scenes untouched
        self.assertEqual(scenes[2]["caption"], "")
        self.assertEqual(len(self.models.calls), 1)
        self.assertEqual(self.models.calls[0]["model"], "gemini-test")
        self.assertEqual(self.saved()["item_overrides"]["day/a1.jpg"]["custom_label"], "Muzeum Narodowe")

    def test_prompt_and_system_instruction_carry_the_grammar_and_no_invention_rules(self):
        self.rewrite(0, self.base_body())
        config = self.models.calls[-1]["config"]
        system = config["system_instruction"].lower()
        for needle in ("odmieniaj", "przypadk", "obcojęzyczne", "nie wymyślaj", "posiłk", "cen", "encyklopedycz",
                       "4–5 sekund", "długość"):
            self.assertIn(needle, system, needle)
        self.assertNotIn("image", json.dumps(config).lower().replace("images", ""))  # text only, no Vision
        prompt = self.prompt()
        self.assertIn("Tryb: nazwa", prompt)
        self.assertIn("Nazwa miejsca: Muzeum Narodowe", prompt)
        self.assertIn("Podpis do przepisania: Stare podpisy", prompt)
        self.assertNotIn(KEY, prompt)
        self.assertNotIn(KEY, json.dumps(config))

    def test_brak_case_removes_the_name_and_rebuilds_the_sentence(self):
        status, body, _raw = self.rewrite(0, self.base_body(place_label="", disabled=True))
        self.assertEqual(status, 200, body)
        prompt = self.prompt()
        self.assertIn("Tryb: brak", prompt)
        self.assertNotIn("Nazwa miejsca:", prompt)
        self.assertIn("usuń nazwę miejsca", self.models.calls[-1]["config"]["system_instruction"].lower())
        self.assertIn("bez wiszących przyimków", self.models.calls[-1]["config"]["system_instruction"])
        override = self.saved()["item_overrides"]["day/a1.jpg"]
        self.assertTrue(override["disabled"])
        self.assertEqual(self.stored_scenes()[0]["caption"], "W Muzeum Narodowym jest spokojnie.")

    def test_api_error_is_polish_and_never_leaks_the_key_or_changes_the_caption(self):
        self.models.error = RuntimeError(f"403 PERMISSION_DENIED for key {KEY}")
        status, body, raw = self.rewrite(0, self.base_body(place_label="Muzeum Narodowe"))
        self.assertEqual(status, 400)
        self.assertNotIn(KEY.encode(), raw)
        self.assertNotIn(b"PERMISSION_DENIED", raw)
        self.assertEqual(self.stored_scenes()[0]["caption"], "Stare podpisy")
        self.assertEqual(self.saved()["item_overrides"]["day/a1.jpg"]["custom_label"], "Muzeum Narodowe")

    def test_missing_key_gives_a_polish_message_and_keeps_the_old_caption(self):
        from photo_inventory.ai.client import AiError
        self.key_mock.side_effect = AiError("Brak klucza Gemini. Dodaj GEMINI_API_KEY=... do lokalnego .env.")
        status, body, raw = self.rewrite(0, self.base_body())
        self.assertEqual(status, 400)
        self.assertIn("Brak klucza", body["error"])
        self.assertEqual(self.client_mock.call_count, 0)
        self.assertEqual(self.stored_scenes()[0]["caption"], "Stare podpisy")

    def test_empty_caption_and_video_or_title_card_scenes_generate_no_text(self):
        self.write_storyboard(captions=["", "Drugi podpis", ""])
        status, body, _raw = self.rewrite(0, self.base_body(caption=""))
        self.assertEqual(status, 400)
        self.assertIn("nie ma podpisu", body["error"])
        self.write_storyboard(scene_types=("photo", "photo", "title_card"))
        status, body, _raw = self.rewrite(2, self.base_body(item="day/b1.jpg"))
        self.assertEqual(status, 400)
        self.assertIn("tylko przy scenie ze zdjęciem", body["error"])
        self.assertEqual(self.client_mock.call_count, 0)

    def test_the_file_must_belong_to_the_scene(self):
        status, body, _raw = self.rewrite(0, self.base_body(item="day/b1.jpg"))
        self.assertEqual(status, 400)
        self.assertIn("nie należy do tej sceny", body["error"])
        self.assertEqual(self.client_mock.call_count, 0)

    def test_altitude_is_used_only_from_250_metres(self):
        self.rewrite(0, self.base_body(altitude_m=240))
        self.assertNotIn("m n.p.m.", self.prompt())
        self.rewrite(0, self.base_body(altitude_m=312))
        self.assertIn("Wysokość: 312 m n.p.m.", self.prompt())

    def test_unusable_model_output_keeps_the_old_caption(self):
        self.models.text = "to nie jest JSON"
        status, body, _raw = self.rewrite(0, self.base_body())
        self.assertEqual(status, 400)
        self.assertEqual(self.stored_scenes()[0]["caption"], "Stare podpisy")

    def test_bad_scene_index_is_rejected(self):
        status, _body, _raw = self.rewrite(9, self.base_body())
        self.assertEqual(status, 400)
        status, _body, _raw = self.call(f"/api/projects/{self.slug}/scenes/x/rewrite-location", data=self.base_body())
        self.assertEqual(status, 400)

    # --- the page itself ----------------------------------------------------------------------

    def test_step_one_is_compact_and_the_selector_hooks_exist(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        for needle in ('id="locationsSummary"', 'id="locationsScanBtn"', "↻ Rozpoznaj / odśwież miejsca z GPS",
                       "Rozpoznaj nazwy miejsc z GPS", "↻ Dostosuj opis", "loc-control", "loc-edit-input", "loc-alt",
                       "/scenes/${sceneIndex}/rewrite-location", "#project=", "setProjectRoute(r.project_id)"):
            self.assertIn(needle, html, needle)
        for gone in ('id="locationsList"', 'id="locationsTransit"', "Rozpoznane miejsca (GPS)", "<details id=\"locationsDetails\""):
            self.assertNotIn(gone, html, gone)
        block = html[html.index("// --- Miejsca z GPS"):html.index("// --- Adres w URL")]
        self.assertNotIn("new Date(", block)
        self.assertIn("setProjectRoute(id);", html)  # opened projects are remembered in the URL

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_inline_script_still_parses_after_the_selector_changes(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        start = html.index("<script>") + len("<script>")
        end = html.index("</script>", start)
        with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as handle:
            handle.write(html[start:end])
            path = handle.name
        try:
            self.assertEqual(subprocess.run(["node", "--check", path], capture_output=True, text=True).returncode, 0)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
