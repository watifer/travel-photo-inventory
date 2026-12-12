from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote
from unittest.mock import patch

from PIL import Image

from photo_inventory.gallery import GalleryStore, build_visits, cluster_zones, haversine_m
from photo_inventory.gallery_web import make_handler, render_page


def _dms(value: float) -> tuple[int, int, float]:
    magnitude = abs(value)
    degrees = int(magnitude)
    minutes_float = (magnitude - degrees) * 60
    minutes = int(minutes_float)
    seconds = (minutes_float - minutes) * 60
    return degrees, minutes, seconds


def _save_jpeg(path: Path, *, date: str | None = None, gps: tuple[float, float] | None = None, color: tuple[int, int, int] = (60, 110, 160)) -> None:
    image = Image.new("RGB", (64, 48), color=color)
    exif = Image.Exif()
    if date:
        exif_ifd = exif.get_ifd(34665)
        exif_ifd[36867] = date
    if gps:
        lat, lon = gps
        gps_ifd = exif.get_ifd(34853)
        gps_ifd.update({
            1: "N" if lat >= 0 else "S",
            2: _dms(lat),
            3: "E" if lon >= 0 else "W",
            4: _dms(lon),
        })
    image.save(path, format="JPEG", exif=exif)
    image.close()


def _synthetic_record(photo_id: str, relative_path: str, lat: float, lon: float, date: str) -> dict[str, object]:
    return {
        "photo_id": photo_id,
        "relative_path": relative_path,
        "capture_sort": date.replace(":", "-", 2),
        "capture_day": date[:10].replace(":", "-"),
        "gps": {
            "latitude_decimal_degrees": lat,
            "longitude_decimal_degrees": lon,
            "status": "obecne",
        },
        "zone_label": "",
    }


class GalleryGeoTests(unittest.TestCase):
    def test_haversine_distance_and_coordinate_validation(self) -> None:
        self.assertAlmostEqual(haversine_m(0, 0, 0, 0.001), 111.195, delta=0.1)
        self.assertAlmostEqual(haversine_m(0, 0.001, 0, 0), 111.195, delta=0.1)
        self.assertEqual(haversine_m(23.5, 58.4, 23.5, 58.4), 0)
        with self.assertRaises(ValueError):
            haversine_m(91, 0, 0, 0)
        with self.assertRaises(ValueError):
            haversine_m(0, float("nan"), 0, 0)

    def test_fixed_anchor_clustering_prevents_transitive_chain_merging(self) -> None:
        records = [
            _synthetic_record("ph-a", "a.jpg", 0, 0, "2026:01:01 08:00:00"),
            _synthetic_record("ph-b", "b.jpg", 0, 0.003, "2026:01:01 09:00:00"),
            _synthetic_record("ph-c", "c.jpg", 0, 0.006, "2026:01:01 10:00:00"),
        ]
        zones = cluster_zones(records, 400)
        self.assertEqual(len(zones), 2)
        self.assertEqual(records[0]["zone_id"], records[1]["zone_id"])
        self.assertNotEqual(records[0]["zone_id"], records[2]["zone_id"])

    def test_same_spatial_zone_repeats_across_days_but_visits_are_separate(self) -> None:
        records = [
            _synthetic_record("ph-hotel-am", "hotel-am.jpg", 23.0, 58.0, "2026:12:01 08:00:00"),
            _synthetic_record("ph-trip", "trip.jpg", 23.5, 58.0, "2026:12:01 10:00:00"),
            _synthetic_record("ph-hotel-pm", "hotel-pm.jpg", 23.0001, 58.0001, "2026:12:01 19:00:00"),
            _synthetic_record("ph-hotel-next-day", "hotel-next-day.jpg", 23.0001, 58.0001, "2026:12:02 08:00:00"),
        ]
        zones = cluster_zones(records, 400)
        visits = build_visits(records, 60)
        hotel_ids = {records[index]["zone_id"] for index in (0, 2, 3)}
        self.assertEqual(len(hotel_ids), 1)
        self.assertEqual(len(zones), 2)
        self.assertNotEqual(records[0]["visit_id"], records[2]["visit_id"])
        self.assertNotEqual(records[0]["visit_id"], records[3]["visit_id"])
        self.assertEqual(len(visits), 4)

    def test_gap_splits_repeat_location_into_distinct_visits(self) -> None:
        records = [
            _synthetic_record("ph-morning", "morning.jpg", 23.0, 58.0, "2026:12:01 08:00:00"),
            _synthetic_record("ph-evening", "evening.jpg", 23.0, 58.0, "2026:12:01 19:00:00"),
        ]
        cluster_zones(records, 400)
        visits = build_visits(records, 60)
        self.assertEqual(len(visits), 2)
        self.assertEqual(records[0]["zone_id"], records[1]["zone_id"])
        self.assertNotEqual(records[0]["visit_id"], records[1]["visit_id"])

    def test_unlocated_or_undated_photos_remain_unassigned_not_dropped(self) -> None:
        records = [
            {
                "photo_id": "ph-unknown",
                "relative_path": "unknown.jpg",
                "capture_sort": None,
                "capture_day": None,
                "gps": {"latitude_decimal_degrees": None, "longitude_decimal_degrees": None, "status": "brak"},
                "zone_label": "",
            }
        ]
        zones = cluster_zones(records, 400)
        visits = build_visits(records, 60)
        self.assertEqual(zones, [])
        self.assertIsNone(records[0]["zone_id"])
        self.assertEqual(len(visits), 1)
        self.assertEqual(records[0]["visit_id"], visits[0]["visit_id"])

    def test_gallery_grouping_handles_an_800_photo_index(self) -> None:
        records = []
        for index in range(800):
            stop = index % 10
            offset = (index // 10) * 0.000001
            records.append(_synthetic_record(
                f"ph-{index:04d}",
                f"photo-{index:04d}.jpg",
                23.0 + stop * 0.01 + offset,
                58.0,
                f"2026:12:{1 + (index % 3):02d} {index % 24:02d}:00:00",
            ))
        zones = cluster_zones(records, 400)
        visits = build_visits(records, 60)
        self.assertEqual(len(records), 800)
        self.assertEqual(len(zones), 10)
        self.assertEqual(sum(zone["photo_count"] for zone in zones), 800)
        self.assertTrue(all(record.get("zone_id") for record in records))
        self.assertTrue(visits)

    def test_invalid_radius_and_visit_gap_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cluster_zones([], 50)
        with self.assertRaises(ValueError):
            build_visits([], 5)


class GalleryStoreTests(unittest.TestCase):
    def test_git_worktree_state_requires_all_private_files_to_be_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            repo = base / "repo"
            source = base / "source"
            repo.mkdir()
            source.mkdir()
            empty_git_config = base / "empty-git-config"
            empty_git_config.write_text("", encoding="utf-8")
            unsafe_root = repo / "private"
            with patch.dict(os.environ, {"GIT_CONFIG_GLOBAL": str(empty_git_config), "GIT_CONFIG_NOSYSTEM": "1"}):
                subprocess.run(["git", "-C", str(repo), "init", "--quiet"], check=True)

                with self.assertRaisesRegex(ValueError, "ignorowany przez .gitignore"):
                    GalleryStore(source, "trip", unsafe_root)
                self.assertFalse(unsafe_root.exists())

                (repo / ".gitignore").write_text("private/gallery_state.json\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "ignorowany przez .gitignore"):
                    GalleryStore(source, "trip", unsafe_root)
                self.assertFalse(unsafe_root.exists())

                (repo / ".gitignore").write_text(
                    "private/gallery_state.json\nprivate/.gallery_state.ignore-check.tmp\nprivate/.gallery_state.*.tmp\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "ignorowany przez .gitignore"):
                    GalleryStore(source, "trip", unsafe_root)
                self.assertFalse(unsafe_root.exists())

                (repo / ".gitignore").write_text("private/\n", encoding="utf-8")
                store = GalleryStore(source, "trip", unsafe_root)
                self.assertTrue(store.state_path.is_file())
                self.assertTrue(store.thumbnail_dir.is_relative_to(unsafe_root.resolve()))

                subprocess.run(
                    ["git", "-C", str(repo), "add", "-f", store.state_path.resolve().relative_to(repo.resolve()).as_posix()],
                    check=True,
                )
                original_state = store.state_path.read_bytes()
                with self.assertRaisesRegex(ValueError, "już pliki śledzone przez Git"):
                    GalleryStore(source, "trip", unsafe_root)
                self.assertEqual(original_state, store.state_path.read_bytes())

    def _make_gallery(self, base: Path) -> tuple[GalleryStore, Path, Path]:
        source = base / "trip-files"
        state_dir = base / "ignored-state"
        source.mkdir()
        _save_jpeg(source / "hotel-am.jpg", date="2026:12:01 08:00:00", gps=(23.0, 58.0))
        _save_jpeg(source / "excursion.jpg", date="2026:12:01 11:00:00", gps=(23.5, 58.0), color=(160, 80, 40))
        _save_jpeg(source / "hotel-pm.jpg", date="2026:12:01 19:00:00", gps=(23.0001, 58.0001), color=(20, 150, 80))
        _save_jpeg(source / "no-metadata.jpg", color=(100, 60, 140))
        store = GalleryStore(source, "test-trip", state_dir)
        return store, source, state_dir

    def test_unlocated_visit_labels_persist_for_the_whole_time_block(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "source"
            source.mkdir()
            state_dir = base / "state"
            _save_jpeg(source / "morning-1.jpg", date="2026:12:01 10:00:00")
            _save_jpeg(source / "morning-2.jpg", date="2026:12:01 10:30:00")
            _save_jpeg(source / "afternoon.jpg", date="2026:12:01 12:30:00")

            store = GalleryStore(source, "no-gps-trip", state_dir)
            unlocated = [visit for visit in store.visits if visit["zone_id"] is None]
            self.assertEqual(sorted(visit["photo_count"] for visit in unlocated), [1, 2])
            morning = next(visit for visit in unlocated if visit["photo_count"] == 2)
            afternoon = next(visit for visit in unlocated if visit["photo_count"] == 1)

            store.set_visit_label(morning["visit_id"], "Wadi Shab")
            immediate = next(visit for visit in store.payload()["visits"] if visit["visit_id"] == morning["visit_id"])
            self.assertEqual(immediate["label"], "Wadi Shab")
            saved_state = json.loads(store.state_path.read_text(encoding="utf-8"))
            labeled_ids = set(morning["photo_ids"])
            self.assertTrue(all(saved_state["photos"][photo_id]["visit_label"] == "Wadi Shab" for photo_id in labeled_ids))

            reopened = GalleryStore(source, "no-gps-trip", state_dir)
            restored_morning = next(visit for visit in reopened.visits if visit["photo_count"] == 2)
            self.assertEqual(restored_morning["label"], "Wadi Shab")
            restored_afternoon = next(visit for visit in reopened.visits if visit["photo_count"] == 1)
            self.assertEqual(restored_afternoon["label"], "")

            reopened.set_visit_label(restored_afternoon["visit_id"], "Nizwa")
            reopened.update_settings(visit_gap_minutes=180)
            merged = next(visit for visit in reopened.visits if visit["zone_id"] is None)
            self.assertEqual(merged["label"], "")
            self.assertEqual(merged["label_conflict"], ["Nizwa", "Wadi Shab"])
            reopened.set_visit_label(merged["visit_id"], "Wycieczka")
            resolved = next(visit for visit in reopened.payload()["visits"] if visit["visit_id"] == merged["visit_id"])
            self.assertEqual(resolved["label"], "Wycieczka")
            self.assertEqual(resolved["label_conflict"], [])

    def test_scan_persists_exif_gps_decisions_labels_and_keeps_source_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            store, source, state_dir = self._make_gallery(base)
            original_bytes = {path.name: path.read_bytes() for path in source.iterdir()}
            self.assertEqual(len(store.records), 4)
            self.assertEqual(len(store.zones), 2)
            self.assertEqual(sum(record["gps"]["status"] == "obecne" for record in store.records), 3)

            hotel = next(zone for zone in store.zones if zone["photo_count"] == 2)
            self.assertEqual(hotel["visit_count"], 2)
            self.assertIn("możliwa baza", hotel["suggestion"])
            store.set_zone_label(hotel["zone_id"], "Hotel")
            hotel_photo = next(record for record in store.records if record["relative_path"] == "hotel-am.jpg")
            store.update_photo(hotel_photo["photo_id"], decision="keep", note="miejsce powrotu")

            state = json.loads(store.state_path.read_text(encoding="utf-8"))
            self.assertIn("gps", state["photos"][hotel_photo["photo_id"]])
            self.assertEqual(state["photos"][hotel_photo["photo_id"]]["gps"]["status"], "obecne")
            self.assertTrue(store.state_path.is_relative_to(state_dir.resolve()))

            reopened = GalleryStore(source, "test-trip", state_dir)
            saved = next(record for record in reopened.records if record["relative_path"] == "hotel-am.jpg")
            self.assertEqual(saved["decision"], "keep")
            self.assertEqual(saved["note"], "miejsce powrotu")
            hotel_after = next(zone for zone in reopened.zones if zone["photo_count"] == 2)
            self.assertEqual(hotel_after["label"], "Hotel")
            self.assertEqual(original_bytes, {path.name: path.read_bytes() for path in source.iterdir()})

    def test_hotel_radius_filter_distance_is_computed_locally(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store, _, _ = self._make_gallery(Path(temporary))
            hotel = next(zone for zone in store.zones if zone["photo_count"] == 2)
            store.update_settings(proximity_zone_id=hotel["zone_id"])
            payload = store.payload()
            distances = {photo["relative_path"]: photo["distance_to_filter_zone_m"] for photo in payload["photos"]}
            self.assertLess(distances["hotel-am.jpg"], 100)
            self.assertGreater(distances["excursion.jpg"], 500)
            self.assertIsNone(distances["no-metadata.jpg"])

    def test_zone_radius_reclusters_without_losing_manual_labels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store, _, _ = self._make_gallery(Path(temporary))
            hotel = next(zone for zone in store.zones if zone["photo_count"] == 2)
            store.set_zone_label(hotel["zone_id"], "Hotel")
            store.update_settings(zone_radius_m=300)
            hotel_records = [record for record in store.records if record["relative_path"].startswith("hotel-")]
            self.assertTrue(all(record["zone_label"] == "Hotel" for record in hotel_records))

    def test_thumbnail_is_local_cached_and_contains_no_exif(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store, source, _ = self._make_gallery(Path(temporary))
            original = (source / "hotel-am.jpg").read_bytes()
            photo = next(record for record in store.records if record["relative_path"] == "hotel-am.jpg")
            thumbnail = store.make_thumbnail(photo["photo_id"])
            self.assertTrue(thumbnail.is_file())
            with Image.open(thumbnail) as image:
                self.assertEqual(dict(image.getexif()), {})
                self.assertLessEqual(image.width, 480)
                self.assertLessEqual(image.height, 360)
            self.assertEqual((source / "hotel-am.jpg").read_bytes(), original)
            self.assertEqual(thumbnail, store.make_thumbnail(photo["photo_id"]))

    def test_state_file_corruption_fails_closed_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            source = base / "source"
            source.mkdir()
            state_dir = base / "state"
            trip_dir = state_dir / "bad-state"
            trip_dir.mkdir(parents=True)
            state_path = trip_dir / "gallery_state.json"
            broken = b"{bad json"
            state_path.write_bytes(broken)
            with self.assertRaisesRegex(ValueError, "Nie można bezpiecznie odczytać"):
                GalleryStore(source, "bad-state", state_dir)
            self.assertEqual(state_path.read_bytes(), broken)


class GalleryWebTests(unittest.TestCase):
    def test_page_is_self_contained_and_has_no_external_assets(self) -> None:
        page = render_page("test-trip", "test-token").decode("utf-8")
        self.assertIn("test-token", page)
        self.assertIn("lazy", page)
        self.assertIn("zoneRadius", page)
        self.assertIn("hideNear", page)
        self.assertIn("Etykieta bloku bez GPS", page)
        self.assertNotIn("https://", page)
        self.assertNotIn("http://", page)

    def test_local_api_autosaves_decisions_and_requires_token(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            store, _, _ = GalleryStoreTests()._make_gallery(Path(temporary))
            photo_id = store.records[0]["photo_id"]
            token = "test-local-token"
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(store, token))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            try:
                request = urllib.request.Request(url + "/api/photo/" + photo_id, data=json.dumps({"decision": "keep", "note": "saved"}).encode(), headers={"Content-Type": "application/json"}, method="POST")
                with self.assertRaises(urllib.error.HTTPError) as rejected:
                    urllib.request.urlopen(request, timeout=5)
                self.assertEqual(rejected.exception.code, 403)
                self.assertIn("Odmowa dostępu", rejected.exception.read().decode("utf-8"))
                rejected.exception.close()

                request = urllib.request.Request(
                    url + "/api/photo/" + photo_id,
                    data=json.dumps({"decision": "keep", "note": "saved"}).encode(),
                    headers={"Content-Type": "application/json", "X-Gallery-Token": token, "Origin": url},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    self.assertEqual(response.status, 200)
                    self.assertTrue(json.loads(response.read())["ok"])
                saved = next(record for record in store.records if record["photo_id"] == photo_id)
                self.assertEqual(saved["decision"], "keep")
                self.assertEqual(saved["note"], "saved")

                zone_id = store.zones[0]["zone_id"]
                request = urllib.request.Request(
                    url + "/api/zone/" + zone_id,
                    data=json.dumps({"label": "Przystanek testowy"}).encode(),
                    headers={"Content-Type": "application/json", "X-Gallery-Token": token, "Origin": url},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    label_payload = json.loads(response.read())["data"]
                returned_zone = next(zone for zone in label_payload["zones"] if zone["zone_id"] == zone_id)
                self.assertEqual(returned_zone["label"], "Przystanek testowy")

                unlocated_visit = next(visit for visit in store.visits if visit["zone_id"] is None)
                request = urllib.request.Request(
                    url + "/api/visit/" + quote(unlocated_visit["visit_id"], safe=""),
                    data=json.dumps({"label": "Wycieczka"}).encode(),
                    headers={"Content-Type": "application/json", "X-Gallery-Token": token, "Origin": url},
                    method="POST",
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    visit_payload = json.loads(response.read())["data"]
                returned_visit = next(visit for visit in visit_payload["visits"] if visit["visit_id"] == unlocated_visit["visit_id"])
                self.assertEqual(returned_visit["label"], "Wycieczka")

                with urllib.request.urlopen(url + "/api/data", timeout=5) as response:
                    payload = json.loads(response.read())
                self.assertEqual(payload["summary"]["photo_count"], 4)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
