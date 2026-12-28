from __future__ import annotations

import hashlib
import io
import json
import os
import re
import tempfile
import threading
import time
import unittest
from datetime import datetime
import wave
import yaml
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from PIL import Image

from photo_inventory.ai.config import load_ai_config
from photo_inventory.cli import main as cli_main
from photo_inventory.creator_web import (
    CreatorApp,
    _clean_state,
    _clean_visual_review_diagnostics,
    _restore_preserve_full_frame_flags,
    _send_download_response,
    create_server,
)
from photo_inventory import merge
from photo_inventory.creator_alternatives import query_terms, rank_alternatives
from photo_inventory.project_scan import _VideoTimeCandidate, project_dir_for


def compact(source: str) -> str:
    return "".join(source.split())


def compact_style(page: str) -> str:
    return compact(page.split("<style>", 1)[1].split("</style>", 1)[0])


def compact_script(page: str) -> str:
    return page.split("<script>", 1)[1].split("</script>", 1)[0]


class PreserveFullFrameTransferTests(unittest.TestCase):
    def test_flags_match_once_by_scene_id_then_photo_occurrence(self):
        old = [
            {"scene_type": "photo", "photo_id": "p1", "scene_id": "stable-a", "preserve_full_frame": True},
            {"scene_type": "photo", "photo_id": "p1", "scene_id": "stable-b"},
            {"scene_type": "video", "photo_id": "v1", "preserve_full_frame": True},
        ]
        new = [
            {"scene_type": "photo", "photo_id": "p1", "scene_id": "stable-b"},
            {"scene_type": "photo", "photo_id": "p1"},
            {"scene_type": "video", "photo_id": "v1"},
        ]
        result = _restore_preserve_full_frame_flags(new, old)
        self.assertNotIn("preserve_full_frame", result[0])
        self.assertTrue(result[1]["preserve_full_frame"])
        self.assertNotIn("preserve_full_frame", result[2])
        self.assertEqual(result[1]["scene_id"], "stable-a")

    def test_flag_does_not_follow_scene_when_photo_id_or_type_changes(self):
        old = [{"scene_type": "photo", "photo_id": "p1", "scene_id": "id-a", "preserve_full_frame": True}]
        result = _restore_preserve_full_frame_flags([
            {"scene_type": "photo", "photo_id": "p2", "scene_id": "id-a"},
            {"scene_type": "video", "photo_id": "p1", "scene_id": "id-a"},
        ], old)
        self.assertTrue(all("preserve_full_frame" not in scene for scene in result))
        duplicate_old = [
            {"scene_type": "photo", "photo_id": "p1", "scene_id": "id-a", "preserve_full_frame": True},
            {"scene_type": "photo", "photo_id": "p1", "scene_id": "id-b"},
        ]
        duplicate_new = [
            {"scene_type": "photo", "photo_id": "p2", "scene_id": "id-a"},
            {"scene_type": "photo", "photo_id": "p1"},
        ]
        restored = _restore_preserve_full_frame_flags(duplicate_new, duplicate_old)
        self.assertTrue(all("preserve_full_frame" not in scene for scene in restored))


class CreatorWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "photos" / "day").mkdir(parents=True)
        Image.new("RGB", (60, 40), (80, 120, 160)).save(self.root / "photos" / "day" / "0.jpg")
        Image.new("RGB", (60, 40), (90, 130, 170)).save(self.root / "photos" / "day" / "1.jpg")
        self.app = CreatorApp(self.root)
        self.project_id = "sample-trip"
        self.project = self.app.project_root / self.project_id
        (self.project / "previews").mkdir(parents=True)
        self.ids = ["000000000001", "000000000002"]
        for index, photo_id in enumerate(self.ids):
            Image.new("RGB", (50, 30), (index * 40, 90, 120)).save(self.project / "previews" / f"{photo_id}.jpg")
        self.write_json("manifest.json", {
            "project_id": self.project_id,
            "source_root": str(self.root / "photos"),
            "photos": [
                {"photo_id": pid, "relative_path": f"day/{i}.jpg", "preview_path": f"previews/{pid}.jpg", "taken_at": None}
                for i, pid in enumerate(self.ids)
            ],
        })
        self.write_json("moments.json", {
            "episodes": [{"moment_id": "moment-1", "photo_ids": self.ids, "alternatives": {self.ids[0]: [self.ids[1]]}}]
        })
        self.app._save_state(self.project, {"title": "Wyjazd", "notes": "Byliśmy w górach."})
        self.app.save_storyboard(self.project_id, {"title": "Wyjazd", "scenes": [
            {"photo_id": self.ids[0], "caption": "Początek", "duration_s": 5},
        ]})
        self.server = create_server(self.app, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.token = self.server.creator_token
        self.assertTrue(self.server.daemon_threads)

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def write_json(self, name, value):
        (self.project / name).write_text(json.dumps(value), encoding="utf-8")

    def request(self, path, *, data=None, token=None, method=None, headers=None, return_headers=False):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(self.base + path, data=body, method=method or ("POST" if data is not None else "GET"))
        if body is not None:
            request.add_header("Content-Type", "application/json")
        request.add_header("X-Creator-Token", token or self.token)
        for key, value in (headers or {}).items():
            request.add_header(key, value)
        try:
            with urlopen(request, timeout=4) as response:
                content_type = response.headers.get("Content-Type", "")
                content = response.read()
                if return_headers:
                    return response.status, content_type, content, response.headers
                return response.status, content_type, content
        except HTTPError as exc:
            try:
                content = exc.read()
                if return_headers:
                    return exc.code, exc.headers.get("Content-Type", ""), content, exc.headers
                return exc.code, exc.headers.get("Content-Type", ""), content
            finally:
                exc.close()

    def wait_job(self, job_id):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            job = self.app.job(job_id)
            if job["status"] in {"done", "error"}:
                return job
            time.sleep(0.01)
        self.fail("Background task did not finish")

    def test_http_projects_settings_and_key_non_disclosure(self):
        key = "secret-test-gemini-key-123456"
        with patch("photo_inventory.creator_web.load_api_key", return_value=key):
            status, _content_type, body = self.request("/api/settings")
            self.assertEqual(status, 200)
            self.assertNotIn(key.encode(), body)
            self.assertIn(key[-4:].encode(), body)
            status, _content_type, body = self.request("/api/settings", data={"api_key": key, "model": "gemini-test", "vision_model": "gemini-vision"})
            self.assertEqual(status, 200)
            self.assertNotIn(key.encode(), body)
            self.assertEqual(json.loads(body)["model"], "gemini-test")
        saved = json.loads(self.app.secret_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["GEMINI_API_KEY"], key)
        if os.name != "nt":
            self.assertEqual(self.app.secret_path.stat().st_mode & 0o777, 0o600)
        status, _content_type, body = self.request("/api/projects")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["projects"][0]["project_id"], self.project_id)

    def test_resume_reuses_saved_concepts_answers_and_selection(self):
        document = {"schema_version": "story-concepts-v1", "questions": ["Gdzie byliście?"], "concepts": [
            {"id": index, "working_title": f"Plan {index}", "narrative_approach": f"Podejście {index}"}
            for index in (1, 2, 3)
        ]}
        (self.project / "storyboard.json").unlink()
        (self.project / "storyboard_preview.html").unlink(missing_ok=True)
        self.app._write_text_atomic(self.project / "story_concepts.json", json.dumps(document, ensure_ascii=False))
        self.app.save_project_state(self.project_id, {
            "answers": "W Gdańsku", "answers_by_question": {" gdzie   byliście? ": "W Gdańsku"}, "selected_concept": 2,
        })
        result = self.app.project(self.project_id)
        self.assertEqual(result["stage"], "concepts")
        self.assertEqual(result["concepts"]["concepts"][1]["id"], 2)
        self.assertEqual(result["state"]["answers"], "W Gdańsku")
        self.assertEqual(result["state"]["answers_by_question"], {"gdzie byliście?": "W Gdańsku"})
        self.assertEqual(result["state"]["selected_concept"], 2)

    def test_step_two_switches_between_concepts_and_editor_and_maps_answers_by_question(self):
        status, _content_type, page = self.request("/")
        self.assertEqual(status, 200)
        html = page.decode("utf-8")
        script = compact_script(html)
        self.assertIn('id="conceptPicker"', html)
        self.assertIn('id="cancelConceptChange"', html)
        self.assertIn('id="activeConceptLabel"', html)
        self.assertRegex(script, r"function\s+normalizeQuestionText\s*\(")
        self.assertRegex(script, r"function\s+currentQuestionAnswerMap\s*\(")
        self.assertRegex(script, r"function\s+legacyQuestionAnswerMap\s*\(")
        for marker in ("questionKey", "answers_by_question", "regenConcepts", "makeStory", "setStep2Mode", "selectedConcept"):
            self.assertIn(marker, script)
        self.assertIn("conceptAnswerMap", script)
        self.assertIn("resetSelection", script)

    def test_story_edits_alternatives_duration_preview_and_traversal(self):
        projects_status, _projects_type, projects_body = self.request("/api/projects")
        self.assertEqual(projects_status, 200)
        cover_url = json.loads(projects_body)["projects"][0]["cover_url"]
        for image_url in (cover_url, f"/api/project/{self.project_id}/thumb/{self.ids[0]}", f"/api/project/{self.project_id}/thumb/{self.ids[1]}"):
            status, content_type, image = self.request(image_url)
            self.assertEqual(status, 200)
            self.assertEqual(content_type, "image/jpeg")
            self.assertTrue(image, "Thumbnail endpoint must return image bytes")
        manifest = self.app._manifest(self.project)
        manifest["photos"][0]["preview_path"] = f"previews\\{self.ids[0]}.jpg"
        self.write_json("manifest.json", manifest)
        status, content_type, image = self.request(f"/api/project/{self.project_id}/thumb/{self.ids[0]}")
        self.assertEqual((status, content_type), (200, "image/jpeg"))
        self.assertTrue(image)
        status, _type, body = self.request(f"/api/project/{self.project_id}/alternatives/{self.ids[0]}")
        self.assertEqual(json.loads(body)["photos"][0]["photo_id"], self.ids[1])
        self.assertIn("similar_photos", json.loads(body))
        storyboard = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        storyboard["scenes"][0]["uncertain"] = True
        storyboard["scenes"][0]["warnings"] = [
            {"field": "caption", "message": "Stara uwaga o podpisie"},
            {"field": "facts_used", "message": "Nieznany fakt"},
        ]
        (self.project / "storyboard.json").write_text(json.dumps(storyboard), encoding="utf-8")
        status, _type, body = self.request(f"/api/project/{self.project_id}/scene", data={"action": "update", "index": 0, "duration_s": 7, "caption": "Nad morzem"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["total_duration_s"], 7)
        edited = self.app.project(self.project_id)["storyboard"]["scenes"][0]
        self.assertEqual(edited["caption"], "Nad morzem")
        self.assertFalse(edited["uncertain"])
        self.assertEqual(edited["warnings"], [{"field": "facts_used", "message": "Nieznany fakt"}])
        status, preview_type, preview = self.request(f"/api/project/{self.project_id}/storyboard-preview")
        self.assertEqual(status, 200)
        self.assertIn("text/html", preview_type)
        self.assertIn("Nad morzem".encode(), preview)
        status, _type, _body = self.request(f"/api/project/{self.project_id}/thumb/../../../../etc/passwd")
        self.assertIn(status, {400, 404})
        with self.assertRaises(ValueError):
            self.app._project_dir("../outside")

    def test_full_frame_flag_is_serialized_only_when_true_and_resets_on_photo_replacement(self):
        manifest = self.app._manifest(self.project)
        for item in manifest["photos"]:
            item["dimensions"] = {"width": 60, "height": 40}
        self.write_json("manifest.json", manifest)
        saved = self.app.save_storyboard(self.project_id, {"title": "Kadry", "scenes": [
            {"photo_id": self.ids[0], "caption": "Kadr", "duration_s": 5, "preserve_full_frame": True},
        ]})
        self.assertTrue(saved["scenes"][0]["preserve_full_frame"])
        self.assertTrue(saved["scenes"][0]["scene_id"])
        preview_html = (self.project / "storyboard_preview.html").read_text(encoding="utf-8")
        self.assertIn("Pełne zdjęcie · tło rozmyte", preview_html)
        summary = self.app.project(self.project_id)
        api_scene = summary["storyboard"]["scenes"][0]
        self.assertEqual((api_scene["width"], api_scene["height"]), (60, 40))
        self.assertTrue(api_scene["crop_eligible"])
        self.assertAlmostEqual(api_scene["top_crop_percent"], 5.9375)
        self.assertAlmostEqual(api_scene["bottom_crop_percent"], 9.6875)
        replaced = self.app.edit_scene(self.project_id, {"action": "replace", "index": 0, "photo_id": self.ids[1]})
        self.assertNotIn("preserve_full_frame", replaced["storyboard"]["scenes"][0])
        saved_false = self.app.save_storyboard(self.project_id, {"title": "Kadry", "scenes": [
            {"photo_id": self.ids[1], "caption": "Kadr", "duration_s": 5, "preserve_full_frame": False},
        ]})
        self.assertNotIn("preserve_full_frame", saved_false["scenes"][0])

    def test_alternatives_default_to_saved_storyboard_exclusions_and_allow_explicit_opt_in(self):
        path = f"/api/project/{self.project_id}/alternatives/{self.ids[1]}"
        status, _content_type, hidden_body = self.request(path)
        self.assertEqual(status, 200)
        self.assertNotIn(self.ids[0], [photo["photo_id"] for photo in json.loads(hidden_body)["photos"]])
        status, _content_type, shown_body = self.request(path + "?include_used=1")
        self.assertEqual(status, 200)
        self.assertIn(self.ids[0], [photo["photo_id"] for photo in json.loads(shown_body)["photos"]])

    def test_gallery_onnx_search_endpoint_excludes_saved_photos_before_burst_dedupe_top1_and_limit(self):
        extra_ids = [f"{number:012d}" for number in range(3, 30)]
        manifest = self.app._manifest(self.project)
        for number, photo_id in enumerate(extra_ids, start=3):
            Image.new("RGB", (32, 24), (number * 7 % 255, 110, 140)).save(self.project / "previews" / f"{photo_id}.jpg")
            manifest["photos"].append({
                "photo_id": photo_id, "relative_path": f"day/{number}.jpg",
                "preview_path": f"previews/{photo_id}.jpg", "taken_at": None,
            })
        self.write_json("manifest.json", manifest)
        all_ids = [*self.ids, *extra_ids]
        bursts = [{"burst_id": "excluded-pair", "photo_ids": [self.ids[1], extra_ids[0]]}]
        bursts.extend({"burst_id": f"single-{photo_id}", "photo_ids": [photo_id]} for photo_id in [self.ids[0], *extra_ids[1:]])
        self.write_json("moments.json", {"episodes": [{"moment_id": "all", "photo_ids": all_ids, "bursts": bursts}]})
        self.app.save_storyboard(self.project_id, {"title": "Wyjazd", "scenes": [
            {"photo_id": self.ids[0], "caption": "Początek", "duration_s": 5},
            {"photo_id": self.ids[1], "caption": "Dalej", "duration_s": 5},
        ]})

        def vector(score):
            return [score, (1 - score**2) ** 0.5]
        scores = {self.ids[0]: 0.999, self.ids[1]: 0.98, extra_ids[0]: 0.96}
        scores.update({photo_id: 0.959 - (index * 0.0007) for index, photo_id in enumerate(extra_ids[1:])})
        fake_index = {"photo_ids": list(scores), "vectors": [vector(score) for score in scores.values()]}
        fake_embedder = Mock()
        fake_embedder.encode_text.return_value = [[1.0, 0.0]]
        with (
            patch("photo_inventory.vision_index.model_status", return_value={"ready": True, "model_id": "siglip-test"}),
            patch("photo_inventory.vision_index.load_cached_embedding_index", return_value=fake_index),
            patch("photo_inventory.vision_index.create_embedder", return_value=fake_embedder),
        ):
            status, _content_type, body = self.request(
                f"/api/project/{self.project_id}/photos/search?{urlencode({'query': 'wielbłąd'})}"
            )
        self.assertEqual(status, 200)
        response = json.loads(body)
        result_ids = [photo["photo_id"] for photo in response["photos"]]
        self.assertEqual(response["matching_mode"], "ONNX · tekst→obraz")
        self.assertEqual(len(result_ids), 24)
        self.assertNotIn(self.ids[0], result_ids, "Stored active-storyboard photos are excluded before ranking")
        self.assertNotIn(self.ids[1], result_ids)
        self.assertIn(extra_ids[0], result_ids, "The best unused frame from a burst survives after its used representative is removed")
        similarities = [photo["similarity"] for photo in response["photos"]]
        self.assertEqual(similarities, sorted(similarities, reverse=True))
        with (
            patch("photo_inventory.vision_index.model_status", return_value={"ready": True, "model_id": "siglip-test"}),
            patch("photo_inventory.vision_index.load_cached_embedding_index", return_value=fake_index),
            patch("photo_inventory.vision_index.create_embedder", return_value=fake_embedder),
        ):
            status, _content_type, body = self.request(
                f"/api/project/{self.project_id}/photos/search?{urlencode({'query': 'wielbłąd', 'include_used': '1'})}"
            )
        self.assertEqual(status, 200)
        opted_in_ids = [photo["photo_id"] for photo in json.loads(body)["photos"]]
        self.assertIn(self.ids[0], opted_in_ids, "Explicit opt-in bypasses the saved-storyboard fallback")

    def test_gallery_search_falls_back_to_lexical_without_an_index(self):
        self.write_json("vision_notes.json", {"photos": [
            {"photo_id": self.ids[1], "vision_notes": "Wielbłąd stoi na piaszczystej drodze."},
        ]})
        with patch("photo_inventory.vision_index.model_status", return_value={"ready": False}):
            status, _content_type, body = self.request(
                f"/api/project/{self.project_id}/photos/search?{urlencode({'query': 'wielbłąd'})}"
            )
        self.assertEqual(status, 200)
        response = json.loads(body)
        self.assertEqual(response["matching_mode"], "Lokalny fallback leksykalny")
        self.assertEqual([photo["photo_id"] for photo in response["photos"]], [self.ids[1]])

    def test_gallery_media_type_is_validated_and_filtered_server_side(self):
        manifest = self.app._manifest(self.project)
        video_id = "abcdef123456"
        manifest["photos"].append({
            "photo_id": video_id, "relative_path": "day/clip.mp4",
            "preview_path": f"previews/{video_id}.jpg", "media_type": "video",
        })
        self.write_json("manifest.json", manifest)
        self.write_json("vision_notes.json", {"photos": [
            {"photo_id": self.ids[1], "vision_notes": "Wielbłąd na pustyni."},
            {"photo_id": video_id, "vision_notes": "Camels walking through a desert."},
        ]})
        with patch("photo_inventory.vision_index.model_status", return_value={"ready": False}):
            photo_status, _type, photo_body = self.request(
                f"/api/project/{self.project_id}/photos/search?query=camel&media_type=photo&include_used=1"
            )
            video_status, _type, video_body = self.request(
                f"/api/project/{self.project_id}/photos/search?query=camel&media_type=video&include_used=1"
            )
        self.assertEqual(photo_status, 200)
        self.assertEqual(video_status, 200)
        self.assertEqual([p["photo_id"] for p in json.loads(photo_body)["photos"]], [self.ids[1]])
        self.assertEqual([p["photo_id"] for p in json.loads(video_body)["photos"]], [video_id])
        bad_status, _type, _body = self.request(
            f"/api/project/{self.project_id}/photos/search?query=camel&media_type=audio"
        )
        self.assertEqual(bad_status, 400)

    def test_alternative_query_searches_notes_folder_tags_and_filenames_without_changing_burst_group(self):
        extra_ids = [f"{number:012d}" for number in range(3, 7)]
        manifest = self.app._manifest(self.project)
        paths = ["generic/vision.jpg", "generic/tag.jpg", "Różowe-auto/filename.jpg", "generic/vision-twin.jpg"]
        tags = [["generic"], ["różowe auta"], ["generic"], ["generic"]]
        for index, (photo_id, relative_path, folder_tags) in enumerate(zip(extra_ids, paths, tags), start=3):
            Image.new("RGB", (50, 30), (index * 20, 110, 140)).save(self.project / "previews" / f"{photo_id}.jpg")
            manifest["photos"].append({
                "photo_id": photo_id, "relative_path": relative_path,
                "preview_path": f"previews/{photo_id}.jpg", "taken_at": None,
                "folder_tags": folder_tags,
            })
        self.write_json("manifest.json", manifest)
        self.write_json("moments.json", {"episodes": [
            {"moment_id": "base", "photo_ids": self.ids, "alternatives": {self.ids[0]: [self.ids[1]]}},
            {"moment_id": "vision", "bursts": [{"burst_id": "vision-burst", "photo_ids": [extra_ids[0], extra_ids[3]]}]},
            {"moment_id": "tags", "bursts": [{"burst_id": "tags-burst", "photo_ids": [extra_ids[1]]}]},
            {"moment_id": "filename", "bursts": [{"burst_id": "filename-burst", "photo_ids": [extra_ids[2]]}]},
        ]})
        self.write_json("vision_notes.json", {"photos": [
            {"photo_id": extra_ids[0], "vision_notes": "Różowy samochód podczas wyjazdu."},
            {"photo_id": extra_ids[3], "vision_notes": "Różowy samochód podczas wyjazdu."},
        ]})
        default_status, _type, default_body = self.request(f"/api/project/{self.project_id}/alternatives/{self.ids[0]}")
        empty_status, _type, empty_body = self.request(f"/api/project/{self.project_id}/alternatives/{self.ids[0]}?query=")
        self.assertEqual((default_status, empty_status), (200, 200))
        default_response, empty_response = json.loads(default_body), json.loads(empty_body)
        self.assertEqual(default_response, empty_response, "An empty query must preserve the automatic recommendations")

        status, _type, body = self.request(f"/api/project/{self.project_id}/alternatives/{self.ids[0]}?query=r%C3%B3%C5%BCowe%20auto")
        self.assertEqual(status, 200)
        response = json.loads(body)
        self.assertEqual([photo["photo_id"] for photo in response["photos"]], [self.ids[1]])
        result_ids = {photo["photo_id"] for photo in response["similar_photos"]}
        self.assertEqual(result_ids, set(extra_ids), "Text alternatives now allow two representatives from a burst")
        self.assertFalse(set(self.ids) & result_ids)

    def test_empty_query_sorts_candidates_without_image_or_lexical_matching(self):
        ids = ["111111111111", "222222222222", "333333333333", "444444444444"]
        by_id = {
            ids[0]: {"photo_id": ids[0], "relative_path": "base.jpg"},
            ids[1]: {"photo_id": ids[1], "relative_path": "jeep.jpg", "folder_tags": ["auto"]},
            ids[2]: {"photo_id": ids[2], "relative_path": "plaża.jpg", "folder_tags": ["plaża"]},
            ids[3]: {"photo_id": ids[3], "relative_path": "below-threshold.jpg"},
        }
        self.write_json("vision_notes.json", {"photos": [
            {"photo_id": ids[0], "vision_notes": "Samochód i kierownica, auto na drodze."},
            *[{"photo_id": photo_id, "vision_notes": "orchid violin satellite"} for photo_id in ids[1:]],
        ]})
        with (
            patch("photo_inventory.creator_alternatives.image_features", side_effect=AssertionError("image matching ran")),
            patch("photo_inventory.creator_alternatives._lexical_strength", side_effect=AssertionError("lexical matching ran")),
        ):
            result = rank_alternatives(
                self.project_id, ids[0], self.project, by_id, {"episodes": []}, "",
                embeddings={ids[0]: [1.0, 0.0], ids[1]: [0.99, 0.01], ids[2]: [0.90, 0.10], ids[3]: [0.76, 0.24]},
                query_embedding=[1.0, 0.0],
            )
        cards = result["similar"]
        self.assertEqual([card["photo_id"] for card in cards], [ids[3], ids[1], ids[2]])
        self.assertTrue(all("similarity" not in card for card in cards))

    def test_onnx_text_query_adaptive_cutoff_keeps_dense_themes_and_rejects_weak_or_empty(self):
        ids = [f"{number:012d}" for number in range(1, 8)]
        by_id = {photo_id: {"photo_id": photo_id, "relative_path": f"{photo_id}.jpg"} for photo_id in ids}

        def vector(similarity):
            return [similarity, (1 - similarity**2) ** 0.5]

        def search(scores):
            embeddings = {ids[0]: vector(1.0)}
            embeddings.update({photo_id: vector(score) for photo_id, score in zip(ids[1:], scores)})
            return rank_alternatives(
                self.project_id, ids[0], self.project, by_id, {"episodes": []}, "wielbłąd",
                embeddings=embeddings, query_embedding=vector(1.0),
            )["similar"]

        sparse = search([0.114, 0.089, 0.080])
        self.assertEqual([card["similarity"] for card in sparse], [0.114, 0.089])
        dense = search([0.113, 0.108, 0.095])
        self.assertEqual([card["similarity"] for card in dense], [0.113, 0.108, 0.095])
        self.assertEqual(search([0.087, 0.080]), [])

    def test_onnx_text_query_uses_only_vector_threshold_order_and_burst_deduplication(self):
        ids = ["111111111111", "222222222222", "333333333333", "444444444444", "555555555555"]
        by_id = {
            ids[0]: {"photo_id": ids[0], "relative_path": "base.jpg"},
            ids[1]: {"photo_id": ids[1], "relative_path": "jeep.jpg", "folder_tags": ["różowe auto"]},
            ids[2]: {"photo_id": ids[2], "relative_path": "plaża.jpg", "folder_tags": ["różowe auto"]},
            ids[3]: {"photo_id": ids[3], "relative_path": "same-burst.jpg"},
            ids[4]: {"photo_id": ids[4], "relative_path": "visually-poor-różowe-auto.jpg", "folder_tags": ["różowe auto"]},
        }
        def vector(similarity):
            return [similarity, (1 - similarity**2) ** 0.5]
        moments = {"episodes": [{"moment_id": "trip", "bursts": [
            {"burst_id": "pair", "photo_ids": [ids[2], ids[3]]},
        ]}]}
        result = rank_alternatives(
            self.project_id, ids[0], self.project, by_id, moments, "różowe auto",
            embeddings={ids[0]: vector(1.0), ids[1]: vector(0.40), ids[2]: vector(0.34), ids[3]: vector(0.31), ids[4]: vector(0.02)},
            query_embedding=vector(1.0),
            vision_config={"text_min_similarity": 0.10, "text_top_margin": 0.50, "lexical_bonus": 0.50, "category_mismatch_penalty": 0.50},
        )
        cards = result["similar"]
        self.assertEqual([card["photo_id"] for card in cards], [ids[1], ids[2], ids[4]])
        self.assertEqual([card["similarity"] for card in cards], [0.4, 0.34, 0.02])
        self.assertEqual(cards[-1]["match_source"], "lexical", "A matching filename/tag must survive low cosine through LEX")

    def test_video_search_cards_expose_media_metadata_for_badges(self):
        photo_id, video_id = "111111111111", "abcdef123456"
        by_id = {
            photo_id: {"photo_id": photo_id, "relative_path": "base.jpg"},
            video_id: {"photo_id": video_id, "relative_path": "street.mp4", "media_type": "video", "duration_s": 73.4, "has_audio": True},
        }
        result = rank_alternatives(
            self.project_id, photo_id, self.project, by_id, {"episodes": []}, "ulica",
            embeddings={photo_id: [1.0, 0.0], video_id: [0.99, 0.1]},
            query_embedding=[1.0, 0.0],
        )
        self.assertEqual(len(result["similar"]), 1)
        card = result["similar"][0]
        self.assertEqual((card["media_type"], card["duration_s"], card["has_audio"]), ("video", 73.4, True))
        self.assertTrue(card["thumb_url"].endswith(video_id))

    def test_vision_index_cli_and_alternative_matching_modes_are_precise(self):
        output = io.StringIO()
        with patch("photo_inventory.vision_index.build_project_index", return_value={"indexed_count": 2}) as build:
            with redirect_stdout(output):
                exit_code = cli_main(["vision", "index", "--project-id", "cli-test-project"])
        self.assertEqual(exit_code, 0)
        self.assertEqual(build.call_args.args[0], project_dir_for("cli-test-project"))

        embedding_path = self.project / "embeddings.npz"
        self.assertFalse(embedding_path.exists())
        with (
            patch("photo_inventory.vision_index.model_status") as model_status,
            patch("photo_inventory.vision_index.load_cached_embedding_index") as load_index,
            patch("photo_inventory.vision_index.create_embedder") as create_embedder,
        ):
            chronological = self.app.alternatives(self.project_id, self.ids[0])
            whitespace = self.app.alternatives(self.project_id, self.ids[0], query="   ")
        self.assertEqual(chronological["matching_mode"], "Kolejność czasowa (czas i GPS)")
        self.assertEqual(whitespace["matching_mode"], "Kolejność czasowa (czas i GPS)")
        self.assertFalse(chronological["index_available"])
        model_status.assert_not_called()
        load_index.assert_not_called()
        create_embedder.assert_not_called()

        fake_index = {"photo_ids": self.ids, "vectors": [[1.0, 0.0], [0.9, 0.1]]}
        fake_embedder = Mock()
        fake_embedder.encode_text.return_value = [[1.0, 0.0]]
        with (
            patch("photo_inventory.vision_index.model_status", return_value={"ready": True, "model_id": "siglip-test"}),
            patch("photo_inventory.vision_index.load_cached_embedding_index", return_value=fake_index) as load_index,
            patch("photo_inventory.vision_index.create_embedder", return_value=fake_embedder),
        ):
            text_mode = self.app.alternatives(self.project_id, self.ids[0], query="szukanie")
        self.assertEqual(text_mode["matching_mode"], "ONNX · tekst→obraz")
        self.assertTrue(text_mode["index_available"])
        load_index.assert_called_once()
        fake_embedder.encode_text.assert_called_once_with(["szukanie"])

    def test_video_scene_alternatives_use_clip_end_and_insert_below_it(self):
        video_id, second_video_id = "abcdef123456", "bcdef1234567"
        manifest = self.app._manifest(self.project)
        manifest["photos"] = [
            {"photo_id": self.ids[0], "relative_path": "day/0.jpg", "preview_path": f"previews/{self.ids[0]}.jpg",
             "media_type": "photo", "taken_at": "2026-06-01T12:00:02"},
            {"photo_id": self.ids[1], "relative_path": "day/1.jpg", "preview_path": f"previews/{self.ids[1]}.jpg",
             "media_type": "photo", "taken_at": "2026-06-01T12:01:00"},
            {"photo_id": video_id, "relative_path": "day/clip.mp4", "preview_path": f"previews/{video_id}.jpg",
             "media_type": "video", "duration_s": 60.0, "taken_at": "2026-06-01T12:00:00"},
            {"photo_id": second_video_id, "relative_path": "day/clip2.mp4", "preview_path": f"previews/{second_video_id}.jpg",
             "media_type": "video", "duration_s": 30.0, "taken_at": "2026-06-01T11:00:00"},
        ]
        self.write_json("manifest.json", manifest)
        self.write_json("storyboard.json", {"title": "Test", "scenes": []})
        self.app.edit_scene(self.project_id, {
            "action": "add-video", "photo_id": video_id, "index": -1,
            "clip_start_s": 0.0, "clip_end_s": 60.0,
        })

        # Default for a video base is its full length (12:01:00); an explicit fragment end
        # of 5 s moves the base to 12:00:05, which puts the early frame first.
        default_ids = [card["photo_id"] for card in self.app.alternatives(self.project_id, video_id)["same_moment"]]
        full_ids = [card["photo_id"] for card in self.app.alternatives(self.project_id, video_id, base_offset_s=60.0)["same_moment"]]
        early_ids = [card["photo_id"] for card in self.app.alternatives(self.project_id, video_id, base_offset_s=5.0)["same_moment"]]
        self.assertEqual(default_ids, full_ids)
        self.assertEqual(default_ids, [self.ids[1], self.ids[0]])
        self.assertEqual(early_ids, [self.ids[0], self.ids[1]])
        self.assertNotIn(video_id, default_ids + early_ids)

        status, _type, body = self.request(f"/api/project/{self.project_id}/alternatives/{video_id}?offset_s=5")
        self.assertEqual(status, 200)
        self.assertEqual([card["photo_id"] for card in json.loads(body)["photos"]], [self.ids[0], self.ids[1]])
        status, _type, body = self.request(f"/api/project/{self.project_id}/alternatives/{video_id}?offset_s=nope")
        self.assertEqual(status, 400)

        # Insert a photo and a clip below the video scene: existing scene and order are kept.
        scenes = self.app.edit_scene(self.project_id, {
            "action": "add", "photo_id": self.ids[1], "index": 0, "caption": "",
        })["storyboard"]["scenes"]
        self.assertEqual([scene["photo_id"] for scene in scenes], [video_id, self.ids[1]])
        scenes = self.app.edit_scene(self.project_id, {
            "action": "add-video", "photo_id": second_video_id, "index": 0,
            "clip_start_s": 0.0, "clip_end_s": 5.0,
        })["storyboard"]["scenes"]
        self.assertEqual([scene["photo_id"] for scene in scenes], [video_id, second_video_id, self.ids[1]])
        self.assertEqual(scenes[0]["scene_type"], "video")

        # Replacing a video scene: a photo becomes a photo scene; a clip becomes a clip scene.
        scenes = self.app.edit_scene(self.project_id, {"action": "replace", "index": 0, "photo_id": self.ids[0]})["storyboard"]["scenes"]
        self.assertEqual((scenes[0]["scene_type"], scenes[0]["photo_id"]), ("photo", self.ids[0]))
        scenes = self.app.edit_scene(self.project_id, {
            "action": "replace-video", "index": 0, "photo_id": video_id, "clip_start_s": 0.0, "clip_end_s": 5.0,
        })["storyboard"]["scenes"]
        self.assertEqual((scenes[0]["scene_type"], scenes[0]["photo_id"]), ("video", video_id))

    def test_ascii_query_stemming_uses_transliterated_suffixes(self):
        self.assertEqual(query_terms("zamków"), ["zamk"])

    def test_empty_query_returns_all_remaining_candidates_without_vision_filter_or_burst_cap(self):
        extra_ids = ["000000000003", "000000000004", "000000000005"]
        manifest = self.app._manifest(self.project)
        for index, photo_id in enumerate(extra_ids, start=3):
            Image.new("RGB", (50, 30), (index * 20, 110, 140)).save(self.project / "previews" / f"{photo_id}.jpg")
            manifest["photos"].append({
                "photo_id": photo_id, "relative_path": f"day{index}/frame.jpg",
                "preview_path": f"previews/{photo_id}.jpg", "taken_at": None,
            })
        self.write_json("manifest.json", manifest)
        self.write_json("moments.json", {"episodes": [
            {"moment_id": "morning", "photo_ids": self.ids, "bursts": [{"burst_id": "morning-burst", "photo_ids": self.ids}]},
            {"moment_id": "evening", "photo_ids": extra_ids[:2], "bursts": [{"burst_id": "evening-burst", "photo_ids": extra_ids[:2]}]},
            {"moment_id": "city", "photo_ids": extra_ids[2:], "bursts": [{"burst_id": "city-burst", "photo_ids": [extra_ids[2]]}]},
        ]})
        self.write_json("vision_notes.json", {"photos": [
            {"photo_id": self.ids[0], "vision_notes": "Widać rodzinę spacerującą po piaszczystych wydmach na pustyni."},
            {"photo_id": extra_ids[0], "vision_notes": "Piaszczyste wydmy na pustyni o zachodzie słońca."},
            {"photo_id": extra_ids[2], "vision_notes": "Jasne mury miasta i ludzie na ulicy."},
        ]})
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/alternatives/{self.ids[0]}")
        self.assertEqual(status, 200)
        response = json.loads(body)
        self.assertEqual([photo["photo_id"] for photo in response["photos"]], [self.ids[1]])
        similar_ids = [photo["photo_id"] for photo in response["similar_photos"]]
        self.assertEqual(similar_ids, extra_ids)
        self.assertNotIn(self.ids[0], similar_ids)
        self.assertNotIn(self.ids[1], similar_ids)
        self.assertTrue(all("similarity" not in photo for photo in response["similar_photos"]))

    def test_ai_video_preference_persists_and_legacy_default_is_derived_once(self):
        state_path = self.project / "creator_state.json"
        document = json.loads(state_path.read_text(encoding="utf-8"))
        document["state"].pop("ai_include_videos", None)
        state_path.write_text(json.dumps(document), encoding="utf-8")
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["photos"].append({"photo_id": "abcdef123456", "media_type": "video"})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertTrue(self.app._state(self.project)["ai_include_videos"], "legacy projects derive the default when no choice is saved")
        saved = self.app.save_project_state(self.project_id, {"ai_include_videos": False})
        self.assertFalse(saved["ai_include_videos"])
        manifest["photos"] = [item for item in manifest["photos"] if item.get("media_type") != "video"]
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertFalse(self.app._state(self.project)["ai_include_videos"])
        manifest["photos"].append({"photo_id": "abcdef123456", "media_type": "video"})
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.assertFalse(self.app._state(self.project)["ai_include_videos"], "rescan/reopen must preserve an explicitly saved false")
        with self.assertRaises(ValueError):
            self.app.save_project_state(self.project_id, {"ai_include_videos": "yes"})

    def test_narration_options_default_save_restore_and_write_into_project_render_config(self):
        state = self.app._state(self.project)
        self.assertEqual((state["narration_mode"], state["voice_id"], state["voice_speed"]), ("subtitles", "bodi", "normal"))
        saved = self.app.save_project_state(self.project_id, {
            "narration_mode": "voiceover", "voice_id": "mako", "voice_speed": "fast",
        })
        self.assertEqual((saved["narration_mode"], saved["voice_id"], saved["voice_speed"]), ("voiceover", "mako", "fast"))
        self.app._write_project_render_files(self.project, saved)
        rendered = yaml.safe_load((self.project / "creator_render_config.yaml").read_text(encoding="utf-8"))
        self.assertEqual(rendered["render"]["narration_mode"], "voiceover")
        self.assertEqual(rendered["render"]["voice_id"], "mako")
        self.assertEqual(rendered["render"]["voice_speed"], "fast")
        with self.assertRaises(ValueError):
            self.app.save_project_state(self.project_id, {"narration_mode": "voice-magic"})

    def test_tts_preview_is_rejected_with_409_during_an_active_render(self):
        backend = Mock()
        self.app.tts_backend = backend
        self.app.active_render_jobs.add("active-render-test")
        try:
            status, _content_type, body = self.request(
                "/api/tts/preview", data={"voice_id": "mako", "voice_speed": "normal"},
            )
        finally:
            self.app.active_render_jobs.discard("active-render-test")
        self.assertEqual(status, 409)
        self.assertEqual(
            json.loads(body)["error"],
            "Trwa generowanie filmu — odsłuch próbki jest tymczasowo zablokowany.",
        )
        backend.generate_audio.assert_not_called()

    def test_tts_preview_endpoint_returns_cached_synthetic_wav_offline(self):
        samples = (400).to_bytes(2, "little", signed=True) * 2400
        backend = Mock()
        backend.generate_audio.return_value = (samples, "audio/L16;rate=24000")
        self.app.tts_backend = backend
        status, content_type, body = self.request("/api/tts/preview", data={"voice_id": "mako", "voice_speed": "normal"})
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "audio/wav")
        with wave.open(io.BytesIO(body), "rb") as audio:
            self.assertEqual((audio.getnchannels(), audio.getsampwidth(), audio.getframerate()), (1, 2, 24000))
            self.assertGreater(audio.getnframes(), 0)
        self.assertEqual(backend.generate_audio.call_args.kwargs["gemini_voice"], "Mako")
        self.assertEqual(backend.generate_audio.call_args.kwargs["style_prompt"], "", "the built-in Mako preset sends no style instruction")
        status_again, _content_type, _body = self.request("/api/tts/preview", data={"voice_id": "mako", "voice_speed": "normal"})
        self.assertEqual(status_again, 200)
        backend.generate_audio.assert_called_once()

    def test_legacy_voice_id_from_saved_state_falls_back_to_configured_default(self):
        state_path = self.project / "creator_state.json"
        document = json.loads(state_path.read_text(encoding="utf-8"))
        document["state"]["voice_id"] = "piotr"
        document["state"]["voice_speed"] = "fast"
        state_path.write_text(json.dumps(document), encoding="utf-8")
        state = self.app._state(self.project)
        self.assertEqual(state["voice_id"], "bodi", "old piotr id migrates smoothly to the new default")
        self.assertEqual(state["voice_speed"], "fast")
        summary = self.app.project(self.project_id)
        self.assertEqual(summary["default_voice_id"], "bodi")
        self.assertEqual(
            [voice["id"] for voice in summary["tts_voices"]],
            ["bodi", "cruz", "neno", "mako", "marek", "zofia", "iapetus", "daw_czyta"],
        )
        self.assertEqual(summary["state"]["voice_id"], "bodi")
        saved = self.app.save_project_state(self.project_id, {"notes": "Bez zmiany głosu."})
        self.assertEqual(saved["voice_id"], "bodi")
        self.assertEqual(
            json.loads(state_path.read_text(encoding="utf-8"))["state"]["voice_id"], "bodi",
            "saving persists the migrated voice id",
        )

    def test_custom_tts_voices_from_config_drive_state_validation_and_ui_payload(self):
        self.app.config_path.write_text(
            "tts:\n"
            "  voices:\n"
            "    moj_lektor:\n"
            "      label: \"Mój Lektor (ciepły)\"\n"
            "      gemini_voice: Kore\n"
            "      style_prompt: \"Czytaj ciepło:\"\n"
            "    drugi:\n"
            "      label: \"Drugi (spokojny)\"\n"
            "      gemini_voice: Fenrir\n",
            encoding="utf-8",
        )
        state = self.app._state(self.project)
        self.assertEqual(state["voice_id"], "moj_lektor", "the first configured voice is the default")
        summary = self.app.project(self.project_id)
        self.assertEqual(
            summary["tts_voices"],
            [
                {"id": "moj_lektor", "label": "Mój Lektor (ciepły)"},
                {"id": "drugi", "label": "Drugi (spokojny)"},
                {"id": "iapetus", "label": "Iapetus (Google Cloud Chirp 3 HD)"},
                {"id": "daw_czyta", "label": "Daw czyta (ElevenLabs)"},
            ],
        )
        self.assertEqual(summary["default_voice_id"], "moj_lektor")
        self.assertEqual(self.app.settings()["tts_default_voice_id"], "moj_lektor")
        saved = self.app.save_project_state(self.project_id, {"voice_id": "drugi"})
        self.assertEqual(saved["voice_id"], "drugi")
        fallback = self.app.save_project_state(self.project_id, {"voice_id": "marek"})
        self.assertEqual(fallback["voice_id"], "moj_lektor", "unknown ids fall back instead of failing")

    def test_tts_preview_accepts_only_voices_from_the_tts_config(self):
        self.app.config_path.write_text(
            "tts:\n  voices:\n    moj_lektor:\n      label: \"Mój\"\n      gemini_voice: Kore\n",
            encoding="utf-8",
        )
        samples = (400).to_bytes(2, "little", signed=True) * 2400
        backend = Mock()
        backend.generate_audio.return_value = (samples, "audio/L16;rate=24000")
        self.app.tts_backend = backend
        status, content_type, body = self.request("/api/tts/preview", data={"voice_id": "moj_lektor"})
        self.assertEqual((status, content_type), (200, "audio/wav"))
        self.assertEqual(backend.generate_audio.call_args.kwargs["gemini_voice"], "Kore")
        status, _content_type, body = self.request("/api/tts/preview", data={"voice_id": "piotr"})
        self.assertEqual(status, 400)
        self.assertIn("Wybierz prawidłowy głos", json.loads(body)["error"])

    def test_use_folder_tags_setting_is_opt_in_and_persisted_without_overwriting_other_config(self):
        status, _content_type, body = self.request("/api/settings")
        self.assertEqual(status, 200)
        self.assertFalse(json.loads(body)["use_folder_tags"])
        saved = self.app.save_settings({"use_folder_tags": True})
        self.assertTrue(saved["use_folder_tags"])
        config = self.root / "config.yaml"
        text = config.read_text(encoding="utf-8")
        self.assertIn("use_folder_tags: true", text)
        self.app.save_settings({"use_folder_tags": False})
        self.assertFalse(self.app.settings()["use_folder_tags"])
        with self.assertRaises(ValueError):
            self.app.save_settings({"use_folder_tags": "yes"})

    def test_settings_save_keeps_config_comments_and_refuses_to_overwrite_unreadable_yaml(self):
        config = self.root / "config.yaml"
        config.write_text(
            "# Mój klucz modelu, nie kasować\n"
            "model: stary-model  # zostaw ten komentarz\n"
            "ai:\n"
            "  # opcja folderów\n"
            "  use_folder_tags: false\n",
            encoding="utf-8",
        )
        self.app.save_settings({"use_folder_tags": True})
        text = config.read_text(encoding="utf-8")
        self.assertIn("# Mój klucz modelu, nie kasować", text)
        self.assertIn("# zostaw ten komentarz", text)
        self.assertIn("# opcja folderów", text)
        self.assertIn("use_folder_tags: true", text)
        self.assertIn("model: stary-model", text)
        broken = "model: [unclosed\n"
        config.write_text(broken, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "nie daje się odczytać"):
            self.app.save_settings({"use_folder_tags": True})
        self.assertEqual(config.read_text(encoding="utf-8"), broken)

    def test_ui_contract_for_stage1_controls(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        for expected in (
            "Wstaw jako scenę nr",
            "picker-insert-number",
            "Lokalizacja",
            "Odśwież zdjęcia i wyszukiwanie",
            "refreshFolderForAlternatives",
            "Zaskocz mnie",
            "Chronologicznie",
        ):
            self.assertIn(expected, html)
        self.assertNotIn("Film realizowany był w", html)
        self.assertNotIn("Odśwież indeks ONNX", html)

    def test_picker_layout_and_document_pip_contract(self):
        html = (Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        for expected in (
            "picker-search-row",
            "picker-filter-row",
            "picker-head",
            "picker-foot",
            "alt-panel-foot",
            "documentPictureInPicture.requestWindow",
            "scene-video-placeholder",
            "video.disablePictureInPicture = documentPipSupported();",
            "pip-toolbar",
            "pip-range",
            "Ustaw początek",
            "Ustaw koniec",
            "pagehide",
        ):
            self.assertIn(expected, html)
        # Native PiP stays only as the fallback branch.
        self.assertIn("video.requestPictureInPicture()", html)
        self.assertLess(html.index("documentPictureInPicture?.requestWindow") if "documentPictureInPicture?.requestWindow" in html else html.index("documentPictureInPicture.requestWindow"), html.index("video.requestPictureInPicture()"))

    def test_adding_media_at_scene_number_k_inserts_without_overwriting(self):
        scenes = [
            {"scene_type": "photo", "photo_id": pid, "caption": f"S{n}", "duration_s": 4.0, "facts_used": [], "uncertain": False}
            for n, pid in enumerate(["000000000011", "000000000012", "000000000013"], start=1)
        ]
        new_id = "000000000014"
        # Only the insertion position is under test; photo-membership validation is skipped here.
        captured: list[list[dict]] = []

        def fake_save(project_id, storyboard, **_kwargs):
            captured.append(storyboard["scenes"])
            return {"scenes": storyboard["scenes"]}

        def photo_order_after(index):
            current = [dict(scene) for scene in scenes]
            with patch.object(self.app, "_read_json", return_value={"title": "Test", "scenes": current}), \
                    patch.object(self.app, "save_storyboard", side_effect=fake_save), \
                    patch.object(self.app, "_summary", return_value={}), \
                    patch.object(self.app, "_manifest", return_value={"photos": []}):
                self.app.edit_scene(self.project_id, {"action": "add", "photo_id": new_id, "index": index, "caption": ""})
            return [scene["photo_id"] for scene in captured[-1]]

        # Position k (1-based) maps to backend index k-2: the picker sends k-2.
        self.assertEqual(photo_order_after(-1), [new_id, "000000000011", "000000000012", "000000000013"])  # k = 1
        self.assertEqual(photo_order_after(0), ["000000000011", new_id, "000000000012", "000000000013"])  # k = 2
        self.assertEqual(photo_order_after(1), ["000000000011", "000000000012", new_id, "000000000013"])  # k = 3
        self.assertEqual(photo_order_after(2), ["000000000011", "000000000012", "000000000013", new_id])  # k = N+1, end

    def test_storyboard_feedback_describes_missing_active_scene_photos_first(self):
        self.app.save_storyboard(self.project_id, {"title": "Wyjazd", "scenes": [
            {"photo_id": self.ids[0], "caption": "Początek", "duration_s": 5},
            {"scene_type": "title_card", "photo_id": None, "caption": "Nowy dzień", "duration_s": 2.5},
        ]})
        progress_seen_before_storyboard = []
        def fake_storyboard(*_args, **_kwargs):
            active_job_id = self.app.active_project_jobs[self.project_id]
            progress_seen_before_storyboard.append(self.app.job(active_job_id)["message"])
            return {"scene_count": 1}

        with (
            patch("photo_inventory.ai.pipeline.run_describe", return_value={"completed_count": 1}) as describe,
            patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=fake_storyboard) as storyboard,
        ):
            job_id = self.app.start_ai_job(self.project_id, "storyboard", {
                "feedback": "Popraw podpisy zgodnie ze zdjęciami.",
                "photo_ids": [self.ids[0]],
            })
            job = self.wait_job(job_id)
        self.assertEqual(job["status"], "done")
        self.assertEqual(describe.call_args.kwargs["photo_ids"], [self.ids[0]])
        self.assertTrue(describe.call_args.kwargs["execute"])
        self.assertTrue(storyboard.called)
        self.assertEqual(progress_seen_before_storyboard, ["Przygotowuję poprawę storyboardu…"])

    def test_creator_storyboard_job_streams_two_stage_progress_and_reports_fallback(self):
        diagnostics = {
            "enabled": True,
            "used": False,
            "fallback": True,
            "fallback_reason": "Krok 2 nie powiódł się po 2 próbach (timeout); użyto Kroku 1",
            "candidates_count": 4,
            "thumbnail_count": 4,
            "candidates_without_preview": 0,
            "kept_count": 1,
            "dropped_photo_ids": [self.ids[1]],
            "thumbnails_kb": 36.5,
            "duration_s": 12.25,
            "retries": 1,
            "retry_reasons": ["timeout"],
        }
        progress_messages = []

        def fake_storyboard(_project_id, **kwargs):
            callback = kwargs["progress_callback"]
            for done, total, message in (
                (0, 2, "Etap 1/2: tworzę tekstowy szkic storyboardu z nadmiarem kadrów…"),
                (1, 2, "Etap 1/2 zakończony; przygotowuję paczkę miniatur do przeglądu…"),
                (1, 2, "Etap 2/2: przegląd miniatur (Vision) i dopracowanie podpisów…"),
                (2, 2, "Etap 2/2: przegląd miniatur nie powiódł się — używam wersji tekstowej z Etapu 1."),
            ):
                callback(done, total, message)
                job_id = self.app.active_project_jobs[self.project_id]
                progress_messages.append(self.app.job(job_id)["message"])
            (self.project / "storyboard.json").write_text(json.dumps({
                "title": "Wyjazd",
                "visual_review": diagnostics,
                "scenes": [{"photo_id": self.ids[0], "caption": "Początek", "duration_s": 5}],
            }), encoding="utf-8")
            return {"scene_count": 1, "visual_review": diagnostics}

        with patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=fake_storyboard) as storyboard:
            job_id = self.app.start_ai_job(self.project_id, "storyboard", {})
            job = self.wait_job(job_id)

        self.assertEqual(job["status"], "done")
        self.assertEqual(progress_messages, [
            "Etap 1/2: tworzę tekstowy szkic storyboardu z nadmiarem kadrów…",
            "Etap 1/2 zakończony; przygotowuję paczkę miniatur do przeglądu…",
            "Etap 2/2: przegląd miniatur (Vision) i dopracowanie podpisów…",
            "Etap 2/2: przegląd miniatur nie powiódł się — używam wersji tekstowej z Etapu 1.",
        ])
        self.assertTrue(callable(storyboard.call_args.kwargs["progress_callback"]))
        self.assertEqual(job["message"], "Gotowe — przegląd miniatur Vision nie powiódł się; zapisano bezpieczny storyboard tekstowy z Etapu 1.")
        self.assertTrue(job["result"]["visual_review"]["fallback"])
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["visual_review"], diagnostics)

    def test_storyboard_does_not_reanalyze_already_described_videos(self):
        video_id, _video_path = self._add_video_media()
        self.app.save_project_state(self.project_id, {"ai_include_videos": True})
        self.write_json("vision_notes.json", {
            "schema_version": "vision-notes-v1",
            "photos": [{"photo_id": video_id, "vision_notes": "Trzy klatki pokazują klip z podróży."}],
        })
        progress_seen_before_storyboard = []

        def fake_storyboard(*_args, **_kwargs):
            active_job_id = self.app.active_project_jobs[self.project_id]
            progress_seen_before_storyboard.append(self.app.job(active_job_id)["message"])
            return {"scene_count": 1}

        with (
            patch("photo_inventory.ai.pipeline.run_describe") as describe,
            patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=fake_storyboard) as storyboard,
        ):
            job_id = self.app.start_ai_job(self.project_id, "storyboard", {})
            job = self.wait_job(job_id)
        self.assertEqual(job["status"], "done", job["message"])
        describe.assert_not_called()
        self.assertTrue(storyboard.called)
        self.assertEqual(progress_seen_before_storyboard, ["Przygotowuję storyboard…"])

    def test_alternative_panel_is_full_width_and_actions_explain_duplicates_and_api_errors(self):
        status, _content_type, page = self.request("/")
        self.assertEqual(status, 200)
        html = page.decode("utf-8")
        style = compact_style(html)
        self.assertIn(".alt-panel{grid-column:1/-1", style)
        self.assertIn(".alt-panel-controls{display:flex;flex-wrap:wrap", style)
        self.assertIn("alt-panel-head", html)
        self.assertIn('panelControls.className = "alt-panel-controls"', compact_script(html))
        self.assertIn("Ten sam moment", html)
        self.assertIn("Podobny temat / kadr", html)
        self.assertIn("alt-search", html)
        self.assertIn("Wpisz słowo lub hasło, aby wyszukać wizualnie", html)
        self.assertIn("puste pole sortuje po czasie", html)
        self.assertIn("Najbliższe czasowo / wyniki wyszukiwania (żółta ramka)", html)
        self.assertIn("Wyczyść", html)
        self.assertIn("ONNX · wyszukiwanie po treści obrazu (wszystkie zdjęcia w projekcie)", html)
        self.assertIn("Odśwież zdjęcia i wyszukiwanie", html)
        self.assertNotIn("Odśwież indeks ONNX", html)
        self.assertIn("/search?query=", html)
        self.assertIn('mediaFilter==="photo"?"&media_type=photo":""', compact(compact_script(html)))
        self.assertIn("Pokaż też już użyte", html)
        self.assertIn("Szukaj po treści zdjęcia", html)
        script = compact_script(html)
        compact_js = compact(script)
        self.assertIn('searchButton.onclick=()=>runSearch(input.value)', compact_js)
        self.assertIn('input.onkeydown=(event)=>{if(event.key==="Enter")', compact_js)
        self.assertIn('clearButton.onclick=()=>{input.value="";saveDraft(input.dataset.draftKey,"");runSearch("");', compact_js)
        self.assertIn('value.trim()?"?query="+encodeURIComponent(value.trim()):""', compact_js)
        self.assertIn('results.replaceChildren()', compact_js)
        self.assertNotIn("obraz↔obraz", html)
        self.assertIn("Wystąpili", html)
        self.assertIn("Lokalizacja", html)
        self.assertNotIn("Film realizowany był w", html)
        self.assertIn("Muzyka", html)
        self.assertIn("id=\"creditOther\"", html)
        self.assertIn("Jeden utwór w linii", html)
        self.assertIn("Narracja na zdjęciach", html)
        self.assertIn("Głos lektora (zamiast napisów)", html)
        self.assertIn('<select id="voiceId"></select>', html)
        self.assertNotIn('value="marek"', html)
        self.assertNotIn('value="piotr"', html)
        self.assertIn("populateVoiceChoices(settings.tts_voices", compact_script(html))
        self.assertIn("option.textContent = voice.label || voice.id", compact_script(html))
        self.assertIn("Trochę wolniej", html)
        self.assertIn("Trochę szybciej", html)
        self.assertIn("Odsłuchaj próbkę", html)
        self.assertIn("/api/tts/preview", html)
        self.assertIn("query=", html)
        self.assertIn("max-height:92vh", compact_style(html))
        self.assertIn("max-height: 62vh", html)
        self.assertIn("Zamknij alternatywy", html)
        for marker in (
            "deleteProjectModal", "Co zostanie trwale usunięte", "Co pozostaje bezpieczne",
            "Oryginalne zdjęcia i folder źródłowy", "Usuń projekt trwale",
            "project-month-group", "source-path-button", "Zamknij komunikat",
            "Wszystkie", "Zdjęcia", "Wideo", "WIDEO ·",
            "Ustaw początek z podglądu", "Ustaw koniec z podglądu",
            "aiIncludeVideos", "Pozwól AI wstawiać klipy wideo do scenariusza", "AI dobierze wstępne fragmenty na podstawie 3 klatek", "Podmień scenę klipem wideo",
            "+ Kolejny fragment", "Dźwięk z wideo", "Plik nie ma ścieżki dźwiękowej",
            "storyboard-warning", "Film można renderować mimo tej uwagi.",
        ):
            self.assertIn(marker, html)
        script = compact_script(html)
        for marker in (
            "sceneNumberForPhoto", "sceneEditInFlight", "conflictDisabled", "showAlternatives",
            "busyLockState", "polishCount", "plansze", "sceny", "group_key",
            "open-source-folder", "resetTransientProjectUi", "clearTransientMessages",
            "feedbackText", "scene-video-preview", "visual.controls = true",
            "parseVideoTime", "formatVideoTime", "mediaFilter", "video_audio", "addVideoToStoryboard", "replace-video",
        ):
            self.assertIn(marker, script)
        self.assertIn("Nie udało się zapisać zmiany", html)
        self.assertIn("Nie udało się wczytać alternatyw", html)
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/scene", data={
            "action": "add", "photo_id": self.ids[0], "index": 0, "caption": "",
        })
        self.assertEqual(status, 400)
        self.assertIn("Każda scena musi wskazywać inne zdjęcie".encode(), body)
        repeated_status, _content_type, repeated_body = self.request(
            f"/api/project/{self.project_id}/scene",
            data={"action": "add", "photo_id": self.ids[0], "index": 0, "caption": "", "allow_duplicate": True},
        )
        self.assertEqual(repeated_status, 200)
        self.assertEqual([scene["photo_id"] for scene in json.loads(repeated_body)["storyboard"]["scenes"]], [self.ids[0], self.ids[0]])

    def test_narrator_mode_is_saved_and_validated_in_creator_state(self):
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/state", data={"narrator_mode": "we"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["state"]["narrator_mode"], "we")
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/state", data={"narrator_mode": "random"})
        self.assertEqual(status, 400)
        self.assertIn("narrator_mode".encode(), body)

    def test_video_encoder_persists_and_legacy_state_defaults_to_auto(self):
        self.write_json("creator_state.json", {"schema_version": "creator-state-v1", "state": {"title": "Trip"}})
        self.assertEqual(self.app.project(self.project_id)["state"]["video_encoder"], "auto")
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}/state", data={"video_encoder": "libx264"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["state"]["video_encoder"], "libx264")
        saved_state = json.loads((self.project / "creator_state.json").read_text(encoding="utf-8"))["state"]
        self.assertEqual(saved_state["video_encoder"], "libx264")
        config = (self.project / "creator_render_config.yaml").read_text(encoding="utf-8")
        self.assertIn("video_encoder: libx264", config)
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}/state", data={"video_encoder": "h264_qsv"}
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["state"]["video_encoder"], "h264_qsv")
        self.assertIn("video_encoder: h264_qsv", (self.project / "creator_render_config.yaml").read_text(encoding="utf-8"))
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}/state", data={"video_encoder": "bad"}
        )
        self.assertEqual(status, 400)

    def test_project_creation_is_backgrounded_and_originals_remain_read_only(self):
        source = self.root / "source"
        source.mkdir()
        image = source / "family.jpg"
        image.write_bytes(b"unchanged")
        original = image.read_bytes()

        def fake_scan(source_dir, project_id, *, project_dir, progress_callback=None, **_kwargs):
            project_dir.mkdir(parents=True, exist_ok=True)
            (project_dir / "previews").mkdir(exist_ok=True)
            self.app._write_text_atomic(project_dir / "manifest.json", json.dumps({"project_id": project_id, "photos": [{"photo_id": self.ids[0], "relative_path": "family.jpg", "preview_path": f"previews/{self.ids[0]}.jpg"}], "summary": {"photo_count": 1}}))
            self.app._write_text_atomic(project_dir / "moments.json", json.dumps({"episodes": [], "vision_photo_ids": []}))
            if progress_callback:
                progress_callback(1, 1, "Gotowe")
            return {"summary": {"photo_count": 1}}

        with patch("photo_inventory.project_scan.scan_project", side_effect=fake_scan):
            project_id, job_id = self.app.create_project({"source_dir": str(source), "title": "Rodzinny urlop", "notes": "Ania w Gdańsku"})
            self.assertEqual(self.wait_job(job_id)["status"], "done")
        self.assertEqual(image.read_bytes(), original)
        self.assertTrue((self.app.project_root / project_id / "creator_state.json").is_file())
        created_state = json.loads((self.app.project_root / project_id / "creator_state.json").read_text(encoding="utf-8"))["state"]
        parsed_created = datetime.fromisoformat(created_state["created_at"])
        self.assertIsNotNone(parsed_created.tzinfo)
        self.assertTrue((self.app.project_root / project_id / "user_notes.txt").is_file())

    def test_creator_ai_jobs_receive_saved_notes_and_story_preferences(self):
        notes = "Alicja prowadziła nas przez pustynne szlaki; wieczorem dołączyliśmy do rodziny."
        vision_path = self.project / "vision_notes.json"
        vision_path.write_text(json.dumps({"photos": [{"photo_id": self.ids[0], "vision_notes": "Droga przez pustynię."}]}), encoding="utf-8")
        response_status, _content_type, response_body = self.request(f"/api/project/{self.project_id}/state", data={
            "notes": notes, "ordering_mode": "person", "focus_person": "Alicja, moja żona, blondynka",
        })
        self.assertEqual(response_status, 200)
        state = json.loads(response_body)["state"]
        self.assertEqual(state["ordering_mode"], "person")
        self.assertTrue(vision_path.exists(), "Saving settings must not clear completed Vision work")
        expected_concepts = {"schema_version": "story-concepts-v1", "questions": [], "concepts": []}

        def fake_concepts(project_id, **kwargs):
            (self.project / "story_concepts.json").write_text(json.dumps(expected_concepts), encoding="utf-8")
            return {"concept_count": 3}

        with patch("photo_inventory.ai.pipeline.run_concepts", side_effect=fake_concepts) as concepts:
            response_status, _content_type, response_body = self.request(f"/api/project/{self.project_id}/concepts", data={})
            self.assertEqual(response_status, 200)
            concepts_job = json.loads(response_body)["job_id"]
            self.assertEqual(self.wait_job(concepts_job)["status"], "done")
            concept_kwargs = concepts.call_args.kwargs
            self.assertEqual(concept_kwargs["ordering_mode"], "person")
            self.assertEqual(concept_kwargs["focus_person"], "Alicja, moja żona, blondynka")
            self.assertEqual(Path(concept_kwargs["facts_path"]).read_text(encoding="utf-8"), notes)

        def fake_storyboard(project_id, **kwargs):
            (self.project / "storyboard.json").write_text(json.dumps({"title": "Tytuł wygenerowany", "scenes": [
                {"photo_id": self.ids[0], "caption": "Scena", "duration_s": 5},
            ]}), encoding="utf-8")
            return {"scene_count": 1}
        with patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=fake_storyboard) as storyboard:
            response_status, _content_type, response_body = self.request(f"/api/project/{self.project_id}/storyboard", data={
                "feedback": "Zachowaj udział Alicji i dodaj scenę przy wydmach.",
                "ordering_mode": "person", "focus_person": "Alicja, moja żona, blondynka",
                "title": "Alicja w bezdrożach Omanu",
            })
            self.assertEqual(response_status, 200)
            storyboard_job = json.loads(response_body)["job_id"]
            self.assertEqual(self.wait_job(storyboard_job)["status"], "done")
            story_kwargs = storyboard.call_args.kwargs
            self.assertEqual(story_kwargs["feedback"], "Zachowaj udział Alicji i dodaj scenę przy wydmach.")
            self.assertEqual(json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))["title"], "Alicja w bezdrożach Omanu")
            self.assertEqual(story_kwargs["ordering_mode"], "person")
            self.assertEqual(story_kwargs["focus_person"], "Alicja, moja żona, blondynka")
            self.assertEqual(Path(story_kwargs["facts_path"]).read_text(encoding="utf-8"), notes)
        self.assertTrue(vision_path.exists())

    def test_blank_intro_title_keeps_selected_concept_title_from_ai(self):
        self.app._save_state(self.project, {"project_name": "Wyjazd", "title": "", "selected_concept": 2})

        def fake_storyboard(project_id, **kwargs):
            (self.project / "storyboard.json").write_text(json.dumps({"title": "Opowieść z koncepcji", "scenes": [
                {"photo_id": self.ids[0], "caption": "Scena", "duration_s": 5},
            ]}), encoding="utf-8")
            return {"scene_count": 1}

        with patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=fake_storyboard):
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/storyboard", data={"concept": 2, "force": True})
            self.assertEqual(status, 200)
            job = self.wait_job(json.loads(body)["job_id"])
        self.assertEqual(job["status"], "done", job.get("message"))
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["title"], "Opowieść z koncepcji")

    def test_step_one_custom_title_updates_existing_storyboard_title(self):
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/state", data={"title": "Alicja w bezdrożach Omanu"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))["title"], "Alicja w bezdrożach Omanu")

    def test_prepare_job_runs_missing_describe_then_concepts(self):
        order = []
        concepts = {"schema_version": "story-concepts-v1", "questions": [], "concepts": [
            {"id": i, "working_title": f"Opowieść {i}", "narrative_approach": "Inna perspektywa"} for i in (1, 2, 3)
        ]}
        def fake_describe(project_id, **kwargs):
            order.append("describe")
            kwargs["progress_callback"](2, 2, "Opisano 2 z 2 zdjęć")
            return {"completed_count": 2, "skipped_count": 0}
        def fake_concepts(project_id, **kwargs):
            order.append("concepts")
            (self.project / "story_concepts.json").write_text(json.dumps(concepts), encoding="utf-8")
            return {"concept_count": 3}
        with patch("photo_inventory.ai.pipeline.run_describe", side_effect=fake_describe), patch("photo_inventory.ai.pipeline.run_concepts", side_effect=fake_concepts) as concept_mock:
            response_status, _content_type, response_body = self.request(f"/api/project/{self.project_id}/prepare", data={})
            self.assertEqual(response_status, 200)
            job_id = json.loads(response_body)["job_id"]
            job = self.wait_job(job_id)
        self.assertEqual(job["status"], "done", job.get("message"))
        self.assertEqual(order, ["describe", "concepts"])
        self.assertEqual(job["result"]["concepts"]["concepts"][0]["id"], 1)
        self.assertEqual(concept_mock.call_args.kwargs["ordering_mode"], "auto")

    def test_switching_concept_generates_fresh_storyboard_with_force_and_no_feedback(self):
        old_storyboard = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(old_storyboard["scenes"][0]["photo_id"], self.ids[0])

        def fake_storyboard(project_id, **kwargs):
            (self.project / "storyboard.json").write_text(json.dumps({
                "title": "Nowy pomysł AI", "concept_id": kwargs["concept"], "scenes": [
                    {"photo_id": self.ids[1], "caption": "Nowa scena dla wybranej koncepcji", "duration_s": 6},
                ],
            }), encoding="utf-8")
            return {"scene_count": 1}
        with patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=fake_storyboard) as storyboard:
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/storyboard", data={
                "concept": 3, "answers": "Jak wyglądała wycieczka?: Spokojna i słoneczna", "title": "Alicja w bezdrożach Omanu", "force": True,
            })
            self.assertEqual(status, 200)
            job = self.wait_job(json.loads(body)["job_id"])
        self.assertEqual(job["status"], "done", job.get("message"))
        kwargs = storyboard.call_args.kwargs
        self.assertEqual(kwargs["concept"], 3)
        self.assertEqual(kwargs["answers"], "Jak wyglądała wycieczka?: Spokojna i słoneczna")
        self.assertIsNone(kwargs["feedback"])
        self.assertTrue(kwargs["force"])
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["title"], "Alicja w bezdrożach Omanu")
        self.assertEqual(saved["concept_id"], 3)
        self.assertEqual([scene["photo_id"] for scene in saved["scenes"]], [self.ids[1]])
        self.assertNotIn(self.ids[0], [scene["photo_id"] for scene in saved["scenes"]])
        self.assertNotIn("storyboard.json już istnieje", job["message"])

    def test_prepare_failure_exposes_resumable_progress(self):
        def temporary_failure(project_id, **kwargs):
            kwargs["progress_callback"](100, 150, "Zapisano 100 z 150 opisów")
            raise RuntimeError("HTTP 503 Service Unavailable")
        with patch("photo_inventory.ai.pipeline.run_describe", side_effect=temporary_failure):
            job_id = self.app.start_ai_job(self.project_id, "prepare", {})
            job = self.wait_job(job_id)
        self.assertEqual(job["status"], "error")
        self.assertEqual(job["phase"], "describe")
        self.assertEqual(job["completed"], 100)
        self.assertEqual(job["total"], 150)
        self.assertIn("503", job["message"])
        with patch("photo_inventory.ai.pipeline.run_describe", side_effect=lambda _project_id, **kwargs: (
            kwargs["progress_callback"](100, 150, "Zapisano 100 z 150 opisów"),
            (_ for _ in ()).throw(RuntimeError("429 RESOURCE_EXHAUSTED per minute")),
        )[1]):
            retry_id = self.app.start_ai_job(self.project_id, "prepare", {})
            retry_job = self.wait_job(retry_id)
        self.assertEqual((retry_job["completed"], retry_job["total"]), (100, 150))
        self.assertIn("liczbę zapytań", retry_job["message"])
        self.assertIn("Ustawienia", retry_job["message"])

    def test_settings_model_names_read_and_match_with_models_prefix(self):
        self.app.config_path.write_text("model: gemini-3.8-flash\nvision_model: gemini-3.5-flash-lite\n", encoding="utf-8")
        status, _content_type, body = self.request("/api/settings")
        self.assertEqual(status, 200)
        settings = json.loads(body)
        self.assertEqual(settings["model"], "gemini-3.8-flash")
        self.assertEqual(settings["vision_model"], "gemini-3.5-flash-lite")
        cli_config = load_ai_config(self.app.config_path)
        self.assertEqual(cli_config.model, settings["model"])
        self.assertEqual(cli_config.vision_model, settings["vision_model"])
        with patch("photo_inventory.ai.pipeline.run_list_models", return_value=[
            ("models/gemini-3.8-flash", "Flash", None, None),
            ("models/gemini-3.5-flash-lite", "Flash Lite", None, None),
        ]):
            job_id = self.app.start_models_job()
            job = self.wait_job(job_id)
        self.assertEqual([model["name"] for model in job["result"]["models"]], ["gemini-3.8-flash", "gemini-3.5-flash-lite"])
        saved = self.app.save_settings({"model": "models/gemini-3.8-flash", "vision_model": "models/gemini-3.5-flash-lite"})
        self.assertEqual(saved["model"], "gemini-3.8-flash")
        self.assertEqual(saved["vision_model"], "gemini-3.5-flash-lite")
        contents = self.app.config_path.read_text(encoding="utf-8")
        self.assertIn("model: gemini-3.8-flash", contents)
        self.assertIn("vision_model: gemini-3.5-flash-lite", contents)

    def test_creator_model_list_filters_models_falls_back_and_keeps_legacy_config(self):
        self.app.config_path.write_text(
            "model: legacy-model\nvision_model: legacy-vision\ntts:\n  model: custom-tts-model\n",
            encoding="utf-8",
        )
        discovered = [
            ("models/gemini-2.5-flash", "Flash", None, None),
            ("models/gemini-3.1-flash-lite", "Lite", None, None),
            ("models/gemini-native-audio", "Audio", None, None),
            ("models/gemini-2.5-flash-preview-tts", "TTS", None, None),
        ]
        with patch("photo_inventory.ai.pipeline.run_list_models", return_value=discovered):
            job = self.wait_job(self.app.start_models_job())
        self.assertEqual(
            [model["name"] for model in job["result"]["models"]],
            ["gemini-2.5-flash", "gemini-3.1-flash-lite"],
        )
        self.assertIn("gemini-2.5-flash-preview-tts", [
            model["name"] for model in job["result"]["tts_models"]
        ])
        settings = self.app.settings()
        self.assertEqual(settings["model"], "legacy-model")
        self.assertEqual(settings["vision_model"], "legacy-vision")
        saved = self.app.save_settings({
            "model": "models/gemini-2.5-flash",
            "vision_model": "models/gemini-3.1-flash-lite",
        })
        self.assertEqual(saved["model"], "gemini-2.5-flash")
        config = yaml.safe_load(self.app.config_path.read_text(encoding="utf-8"))
        self.assertEqual(config["model"], "gemini-2.5-flash")
        self.assertEqual(config["vision_model"], "gemini-3.1-flash-lite")
        self.assertEqual(config["tts"]["model"], "custom-tts-model")

        with patch("photo_inventory.ai.pipeline.run_list_models", return_value=[]):
            empty_job = self.wait_job(self.app.start_models_job())
        self.assertEqual(
            [model["name"] for model in empty_job["result"]["models"]],
            ["gemini-2.5-flash", "gemini-2.5-flash-lite"],
        )
        self.assertEqual(yaml.safe_load(self.app.config_path.read_text(encoding="utf-8"))["tts"]["model"], "custom-tts-model")

    def test_tts_model_and_rpm_settings_are_loaded_saved_and_keep_other_config(self):
        self.app.config_path.write_text(
            "model: gemini-main\n"
            "vision_model: gemini-vision\n"
            "tts:\n  model: gemini-2.5-flash-preview-tts\n  max_requests_per_minute: 9\n"
            "  max_gain_db: 14\n  voices:\n    marek:\n      label: \"Marek\"\n      gemini_voice: Charon\n",
            encoding="utf-8",
        )
        status, _content_type, body = self.request("/api/settings")
        self.assertEqual(status, 200)
        settings = json.loads(body)
        self.assertEqual(settings["tts_model"], "gemini-2.5-flash-preview-tts")
        self.assertEqual(settings["tts_max_requests_per_minute"], 9.0)
        status, _content_type, body = self.request("/api/settings", data={
            "tts_model": "gemini-3.8-flash-lite-tts",
            "tts_max_requests_per_minute": 8.5,
        })
        self.assertEqual(status, 200)
        saved = json.loads(body)
        self.assertEqual(saved["tts_model"], "gemini-3.8-flash-lite-tts")
        self.assertEqual(saved["tts_max_requests_per_minute"], 8.5)
        raw = yaml.safe_load(self.app.config_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["model"], "gemini-main")
        self.assertEqual(raw["tts"]["max_gain_db"], 14)
        self.assertEqual(raw["tts"]["voices"]["marek"]["gemini_voice"], "Charon")

    def test_tts_settings_controls_are_present_in_creator_ui(self):
        _status, _content_type, page = self.request("/")
        html = page.decode("utf-8")
        self.assertIn('id="ttsModel"', html)
        self.assertIn('id="ttsModelChoices"', html)
        self.assertIn("populateTtsModelChoices(keepTts, j.result.tts_models || options)", html)
        self.assertIn("Model lektora (TTS)", html)
        self.assertIn("gemini-3.8-flash-lite-tts", html)
        self.assertIn('id="ttsRequestsPerMinute"', html)
        self.assertIn("Limit zapytań lektora / min (RPM)", html)
        self.assertIn("Tier 1 Google AI ma limit 10/min", html)

    def test_response_csp_allows_audio_preview_data_urls(self):
        request = Request(self.base + "/", headers={"X-Creator-Token": self.token})
        with urlopen(request, timeout=4) as response:
            policy = response.headers.get("Content-Security-Policy", "")
        self.assertIn("media-src 'self' data:", policy)

    def test_direct_preview_csp_and_no_blob_thumbnail_loader(self):
        status, content_type, page = self.request("/")
        self.assertEqual(status, 200)
        html = page.decode("utf-8")
        self.assertIn("img-src 'self' data: blob:", html)
        self.assertIn("/api/projects/", html)
        self.assertNotIn("URL.createObjectURL", html)
        script = compact_script(html)
        self.assertNotIn("blob:", script)
        self.assertRegex(script, r"loading\s*=\s*['\"]lazy")
        self.assertIn("insertBelowLabel", script)
        self.assertIn("add.textContent", script)
        self.assertNotIn("Dołóż obok", script)
        self.assertIn("Dodano zdjęcie jako Scena", script)
        self.assertIn("Czy na pewno usunąć Scenę", script)
        self.assertNotIn("Odśwież podgląd", html)
        self.assertIn("Masz już ułożony scenariusz — czy zastąpić go nowym?", script)
        self.assertIn("im konkretniej wskażesz scenę lub dopiszesz", html)
        self.assertIn("Zachowaj zdjęcia", html)
        self.assertIn("dodaj więcej humoru", html)  # the full examples now live in the textarea placeholder
        self.assertIn("podmień zdjęcie w scenie 4", html)
        self.assertIn("Usuń scenę 12", html)
        self.assertIn("tylko podpisy", html)
        self.assertIn('id="feedbackText"', html)
        self.assertIn('class="feedback-prompt"', html)
        self.assertIn('rows="10"', html)
        self.assertIn("min-height: 230px", html)
        self.assertIn("resize: vertical", html)
        self.assertIn("Jak pisać poprawkę", html)
        image_status, image_type, image = self.request(f"/api/projects/{self.project_id}/preview/{self.ids[0]}")
        self.assertEqual((image_status, image_type), (200, "image/jpeg"))
        self.assertTrue(image)
        original_status, original_type, original = self.request(f"/api/projects/{self.project_id}/original/{self.ids[0]}")
        self.assertEqual((original_status, original_type), (200, "image/jpeg"))
        self.assertTrue(original)
        with urlopen(self.base + "/", timeout=4) as response:
            cookie = response.headers.get("Set-Cookie", "").split(";", 1)[0]
        request = Request(self.base + f"/api/projects/{self.project_id}/preview/{self.ids[1]}", headers={"Cookie": cookie})
        with urlopen(request, timeout=4) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("Content-Type"), "image/jpeg")
            self.assertTrue(response.read())

    def test_music_volume_is_normalized_for_step_one_resave_and_legacy_zero(self):
        for legacy, expected in ((0.0, 0.4), (0.2, 0.2), (0.35, 0.4), (0.5, 0.4), (0.65, 0.65)):
            self.write_json("creator_state.json", {"schema_version": "creator-state-v1", "state": {
                "title": "Trip name", "subtitle": "Intro title", "music_volume": legacy,
            }})
            loaded = self.app.project(self.project_id)["state"]
            self.assertEqual(loaded["music_volume"], expected)
            self.assertGreater(loaded["music_volume"], 0)
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/state", data={
                "project_name": "Trip name", "title": "Intro title", "music_volume": 0.2,
            })
            self.assertEqual(status, 200)
            saved = json.loads(body)["state"]
            self.assertEqual(saved["music_volume"], 0.2)
            self.assertGreater(saved["music_volume"], 0)
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/state", data={"music_volume": 0.0})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["state"]["music_volume"], 0.4)
        render_config = (self.project / "creator_render_config.yaml").read_text(encoding="utf-8")
        self.assertIn("music_volume: 0.4", render_config)

    def test_step_one_project_name_and_intro_title_are_distinct(self):
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/state", data={
            "project_name": "Wakacje rodzinne", "title": "Podróż przez Oman", "subtitle": "Oman", "year": "2026",
        })
        self.assertEqual(status, 200)
        state = json.loads(body)["state"]
        self.assertEqual(state["project_name"], "Wakacje rodzinne")
        self.assertEqual(state["title"], "Podróż przez Oman")
        self.assertEqual(state["subtitle"], "Oman")
        self.assertEqual(state["year"], "2026")
        self.assertEqual(self.app.project(self.project_id)["title"], "Wakacje rodzinne")
        self.assertEqual(json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))["title"], "Podróż przez Oman")

    def test_landscape_fit_state_defaults_and_rejects_invalid_values(self):
        self.assertEqual(_clean_state({})["landscape_fit"], "fill")
        self.assertEqual(_clean_state({"landscape_fit": "fill"})["landscape_fit"], "fill")
        with self.assertRaisesRegex(ValueError, "landscape_fit"):
            _clean_state({"landscape_fit": "crop"})
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        script = compact(compact_script(page))
        self.assertIn('id="landscapeFit"', page)
        self.assertIn('landscape_fit:$("landscapeFit").value', script)
        self.assertIn('$("landscapeFit").value=s.landscape_fit||creatorDefaults.landscapeFit', script)
        self.assertIn('creatorDefaults.landscapeFit=settings.landscape_fit_default', compact(script))

    def test_landscape_fit_inherits_base_config_for_new_projects_and_saved_choice_wins(self):
        self.app.config_path.write_text("render:\n  landscape_fit: fill\n", encoding="utf-8")
        state_path = self.project / "creator_state.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        state["state"]["landscape_fit"] = "blur"
        state_path.write_text(json.dumps(state), encoding="utf-8")
        self.assertEqual(self.app._state(self.project)["landscape_fit"], "blur")
        state["state"].pop("landscape_fit", None)
        state_path.write_text(json.dumps(state), encoding="utf-8")
        self.assertEqual(self.app._state(self.project)["landscape_fit"], "fill")
        self.app.save_project_state(self.project_id, {"landscape_fit": "blur"})
        self.assertEqual(self.app._state(self.project)["landscape_fit"], "blur")
        settings = self.app.settings()
        self.assertEqual(settings["landscape_fit_default"], "fill")

    def test_voiceover_tail_margin_is_configured_and_dynamic_only_in_voice_mode(self):
        self.app.config_path.write_text(
            "render:\n  landscape_fit: fill\ntts:\n  tail_margin_s: 1.75\n",
            encoding="utf-8",
        )
        settings = self.app.settings()
        self.assertEqual(settings["tts_tail_margin_s"], 1.75)
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        script = compact(compact_script(page))
        self.assertIn('id="voiceoverMarginHelp"', page)
        self.assertIn('<div id="voiceoverOptions" class="hidden">', page)
        self.assertIn('creatorDefaults.tailMarginS=Number(settings.tts_tail_margin_s)', script)
        self.assertIn('toLocaleString("pl-PL"', script)
        self.assertIn('classList.toggle("hidden",!voiceMode)', script)

    def test_creator_render_config_inherits_non_ui_render_options(self):
        self.app.config_path.write_text(
            "threads: 6\nrender:\n  profiles:\n    final:\n      width: 3840\n      height: 2160\n  font_path: /fonts/custom.ttf\n  threads: 3\n  custom_option: true\n  landscape_fit: blur\n  ken_burns_zoom: 0.23\n  ken_burns_pan: 0.73\n  ken_burns_zoom_scale: 1.25\n  ken_burns_pan_scale: 1.5\n",
            encoding="utf-8",
        )
        self.app._write_project_render_files(self.project, {"include_credits": True, "motion": "standard"})
        import yaml
        written = yaml.safe_load((self.project / "creator_render_config.yaml").read_text(encoding="utf-8"))["render"]
        self.assertEqual(written["profiles"]["final"], {"width": 3840, "height": 2160})
        self.assertEqual(written["threads"], 3)
        self.assertEqual(written["font_path"], "/fonts/custom.ttf")
        self.assertTrue(written["custom_option"])
        self.assertEqual((written["ken_burns_zoom"], written["ken_burns_pan"]), (0.15, 0.60))
        self.assertEqual(written["landscape_fit"], "blur")
        self.assertEqual((written["ken_burns_zoom_scale"], written["ken_burns_pan_scale"]), (1.25, 1.5))
        self.assertEqual(self.app.settings()["landscape_fit_default"], "blur")
        for preset, expected in (("soft", (0.06, 0.30)), ("off", (0.0, 0.0))):
            self.app._write_project_render_files(self.project, {"include_credits": True, "motion": preset})
            preset_values = yaml.safe_load(
                (self.project / "creator_render_config.yaml").read_text(encoding="utf-8")
            )["render"]
            self.assertEqual((preset_values["ken_burns_zoom"], preset_values["ken_burns_pan"]), expected)

        self.app.config_path.write_text(
            "render:\n  ken_burns_zoom: 0.23\n  ken_burns_pan: 0.73\n  landscape_fit: fill\n",
            encoding="utf-8",
        )
        self.app._write_project_render_files(self.project, {"include_credits": True, "motion": "standard", "landscape_fit": "fill"})
        fill_values = yaml.safe_load(
            (self.project / "creator_render_config.yaml").read_text(encoding="utf-8")
        )["render"]
        self.assertEqual((fill_values["ken_burns_zoom"], fill_values["ken_burns_pan"]), (0.15, 0.95))
        self.app._write_project_render_files(self.project, {"include_credits": True, "motion": "soft", "landscape_fit": "fill"})
        fill_soft = yaml.safe_load(
            (self.project / "creator_render_config.yaml").read_text(encoding="utf-8")
        )["render"]
        self.assertEqual((fill_soft["ken_burns_zoom"], fill_soft["ken_burns_pan"]), (0.06, 0.55))
        self.app._write_project_render_files(self.project, {"include_credits": True, "motion": "off", "landscape_fit": "fill"})
        overridden = yaml.safe_load(
            (self.project / "creator_render_config.yaml").read_text(encoding="utf-8")
        )["render"]
        self.assertEqual((overridden["ken_burns_zoom"], overridden["ken_burns_pan"]), (0.0, 0.0))
        self.assertEqual(overridden["landscape_fit"], "fill")

    def test_storyboard_save_accepts_more_than_100_scenes(self):
        scenes = [{"scene_type": "title_card", "photo_id": None, "caption": f"Rozdział {i}", "duration_s": 2.5} for i in range(105)]
        saved = self.app.save_storyboard(self.project_id, {"title": "Długi film", "scenes": scenes})
        self.assertEqual(len(saved["scenes"]), 105)
        self.assertEqual(len(self.app.project(self.project_id)["storyboard"]["scenes"]), 105)

    def test_creator_ui_keeps_advisory_and_draft_interactions_nonblocking(self):
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        script = compact(compact_script(page))
        self.assertIn("do 100 scen (wskazówka)", page)
        self.assertIn("sceneCountWarning", script)
        self.assertIn("przygotowanieirendermogąpotrwaćdłużej", script)
        self.assertIn("sessionStorage.getItem(draftStorageKey(id))", script)
        self.assertIn('data-draft-key="feedback"', page)
        self.assertIn('saveDraft(input.dataset.draftKey,"")', script)
        self.assertIn("awaitflushSave();awaitstartTask(", script)
        self.assertIn('if(project?.project_id&&project.project_id!==id)clearProjectDraft(project.project_id)', script)
        self.assertIn('clearProjectDraft(project?.project_id);project=null', script)
        self.assertIn('if(opening)requestAnimationFrame(()=>$("feedbackText").focus())', script)
        self.assertIn('Wpisz,cochceszpoprawić.', script)
        self.assertIn('do 100 scen (wskazówka)', page)
        self.assertIn('Maksimum scen (do 100, wskazówka)', page)

    def test_storyboard_has_one_scene_and_duration_counter_in_all_editor_states(self):
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        script = compact(compact_script(page))
        self.assertEqual(page.count("data-storyboard-summary-counter"), 1)
        self.assertIn('<b id="sceneCount" data-storyboard-summary-counter>', page)
        self.assertIn('mode==="editor"&&project?.storyboard?"editor":"concepts"', script)
        self.assertIn('project.storyboard?"editor":"concepts"', script)
        self.assertIn('conceptTitle?`Aktywnakoncepcja', script)
        self.assertIn(':"Gotowyscenariusz"', script)
        summary_update = script.split('$("renderSummary").textContent=', 2)[-1].split(";", 1)[0]
        self.assertNotIn("${count}", summary_update)
        self.assertNotIn("${fmt(estimated)}", summary_update)
        self.assertIn('$("filmDuration").textContent=fmt(estimated)', script)

    def test_ui_has_top_level_rescan_controls_and_no_uncertain_fallback_banner(self):
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        script = compact(compact_script(page))
        self.assertIn('id="rescanStep1Btn"', page)
        self.assertIn('id="rescanStep2Btn"', page)
        self.assertIn('$("rescanStep1Btn").onclick=()=>rescanProject($("rescanStep1Btn"))', script)
        self.assertIn('$("rescanStep2Btn").onclick=()=>rescanProject($("rescanStep2Btn"))', script)
        self.assertIn('allPhotos.some((media)=>media.media_type==="video")||aiVideoOptionTouched', script)
        self.assertNotIn('if(scene.uncertain&&!advisoryWarnings.length)', script)
        self.assertIn('scene.warnings.slice(0,5)', script)
        self.assertIn('syncProjectMediaUi()', script)
        rescan_helper = script.split("asyncfunctionrescanProject", 1)[1].split("functionshowTaskButton", 1)[0]
        self.assertNotIn("activeQuery", rescan_helper)
        self.assertIn("onRefreshed", rescan_helper)
        self.assertIn("awaitcallback(job)", script)
        self.assertIn("watchActiveProjectJob(project.active_job_id)", script)
        self.assertIn("active_job_id", script)
        self.assertIn("maxConsecutiveFailures=15", script)
        self.assertIn("status>=400&&status<500", script)
        self.assertIn("activeJobPollStops", script)
        self.assertIn("for(conststopof[...activeJobPollStops])stop()", script)
        self.assertIn('job.message||"Zadaniezakończone."', script)
        self.assertIn("status.textContent=j.message||", script)
        self.assertIn('class="video-option-label"', page)
        self.assertIn('class="video-option-checkbox"', page)
        self.assertIn('width: 1.5em', page)

    def test_manual_storyboard_save_accepts_optional_beats_and_expires_plan_checks_on_edit(self):
        story_plan = [{"beat_index": 1, "title": "Otwarcie", "moment_ids": ["moment-1"], "note": "Początek."}]
        generated = {
            "title": "Wyjazd",
            "story_plan": story_plan,
            "plan_checks": {"status": "review", "warnings": ["Stara uwaga"], "stats": {}},
            "scenes": [
                {"scene_type": "title_card", "photo_id": None, "caption": "Ręczny rozdział", "duration_s": 2.5},
                {"scene_type": "photo", "photo_id": self.ids[0], "caption": "Kadr.", "duration_s": 5, "beat_index": 1},
            ],
        }
        manual_save = self.app.save_storyboard(self.project_id, generated)
        self.assertEqual(manual_save["scenes"][0]["scene_type"], "title_card")
        self.assertEqual(manual_save["scenes"][1]["beat_index"], 1)
        self.assertEqual(manual_save["story_plan"], story_plan)
        self.assertNotIn("plan_checks", manual_save)

        self.app.save_storyboard(self.project_id, generated, preserve_plan_checks=True)
        preview_path = self.project / "storyboard_preview.html"
        self.assertIn("Kontrola planu", preview_path.read_text(encoding="utf-8"))
        edited = self.app.edit_scene(self.project_id, {"action": "update", "index": 1, "caption": "Ręcznie poprawiony kadr."})
        self.assertNotIn("plan_checks", edited["storyboard"])
        self.assertNotIn("Kontrola planu", preview_path.read_text(encoding="utf-8"))

    def test_storyboard_save_round_trips_sanitized_threads_and_generation_metrics(self):
        review = {
            "enabled": True,
            "used": True,
            "fallback": False,
            "fallback_reason": None,
            "story_threads": [
                {"theme": "cień i światło", "aliases": ["C01", "C02"], "extra": "discard"},
                {"theme": "nieznany alias", "aliases": ["C99", "not-an-alias"]},
            ],
            "style_metrics": {
                "media_scene_count": 999,
                "empty_caption_count": 7,
                "empty_caption_ratio": 1.5,
                "photo_only_scene_count": 4,
                "empty_photo_caption_count": 2,
                "empty_photo_caption_ratio": 0.5,
                "catalog_phrase_count": 3,
                "time_marker_opener_count": 2,
                "captions_over_14_words": 2.5,
                "unknown": 12,
                "participle_tail_count": True,
            },
        }
        supplied_metrics = {
            "media_scene_count": 999,
            "empty_caption_count": 7,
            "empty_caption_ratio": 0.25,
            "photo_only_scene_count": 8,
            "empty_photo_caption_count": 1,
            "empty_photo_caption_ratio": 0.125,
            "catalog_phrase_count": 6,
            "time_marker_opener_count": 4,
            "caption_word_count_total": 22,
            "unknown": 12,
            "fragile_opener_count": float("nan"),
        }
        saved = self.app.save_storyboard(self.project_id, {
            "title": "Wątek i oddech",
            "story_threads": review["story_threads"],
            "style_metrics": supplied_metrics,
            "visual_review": review,
            "scenes": [
                {"photo_id": self.ids[0], "caption": "Pierwszy kadr.", "duration_s": 5},
                {"photo_id": self.ids[1], "caption": "Drugi kadr.", "duration_s": 5},
            ],
        })
        expected_threads = [{"theme": "cień i światło", "aliases": ["C01", "C02"]}]
        expected_metrics = {
            "media_scene_count": 999,
            "empty_caption_count": 7,
            "empty_caption_ratio": 0.25,
            "photo_only_scene_count": 8,
            "empty_photo_caption_count": 1,
            "empty_photo_caption_ratio": 0.125,
            "catalog_phrase_count": 6,
            "time_marker_opener_count": 4,
            "caption_word_count_total": 22,
        }
        self.assertEqual(saved["story_threads"], expected_threads)
        self.assertEqual(saved["style_metrics"], expected_metrics)
        self.assertEqual(saved["visual_review"]["story_threads"], expected_threads)
        self.assertEqual(saved["visual_review"]["style_metrics"], {
            "media_scene_count": 999,
            "empty_caption_count": 7,
            "photo_only_scene_count": 4,
            "empty_photo_caption_count": 2,
            "empty_photo_caption_ratio": 0.5,
            "catalog_phrase_count": 3,
            "time_marker_opener_count": 2,
        })
        self.assertEqual(json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))["style_metrics"], expected_metrics)

    def test_clean_visual_review_diagnostics_filters_invalid_optional_style_metadata(self):
        cleaned = _clean_visual_review_diagnostics({
            "enabled": True, "used": True, "fallback": False,
            "duration_s": 10 ** 400,
            "facts_truncated": True,
            "answers_truncated": False,
            "retry_reasons": ["api_error_4xx", "timeout", "Authorization: secret", 17],
            "story_threads": [
                {"theme": "woda i kamienie", "aliases": ["C01", "C02", "C01"]},
                {"theme": "za krótki", "aliases": ["C03"]},
                {"theme": "zła ścieżka C:/private", "aliases": ["C04", "C05"]},
            ],
            "style_metrics": {
                "media_scene_count": 10 ** 400,
                "empty_caption_count": 2,
                "empty_caption_ratio": 0.4,
                "see_say_opener_count": float("inf"),
                "caption_word_count_total": -1,
                "unrecognized": 4,
            },
        })
        self.assertEqual(cleaned["story_threads"], [{"theme": "woda i kamienie", "aliases": ["C01", "C02"]}])
        self.assertEqual(cleaned["style_metrics"], {"empty_caption_count": 2, "empty_caption_ratio": 0.4})
        self.assertEqual(cleaned["retry_reasons"], ["api_error_4xx", "timeout"])
        self.assertTrue(cleaned["facts_truncated"])
        self.assertFalse(cleaned["answers_truncated"])
        self.assertNotIn("duration_s", cleaned)

    def test_concept_cards_render_beats_safely_and_legacy_without_beats(self):
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        script = compact(compact_script(page))
        self.assertIn("Array.isArray(c.beats)", script)
        self.assertIn("if(beats.length)", script)
        self.assertIn('item.textContent=beat.title', script)
        self.assertIn('beatList.className="concept-beatsmuted"', script)

    def test_caption_limit_is_500_and_501_is_rejected(self):
        self.app.save_storyboard(self.project_id, {"title": "Limit", "scenes": [
            {"photo_id": self.ids[0], "caption": "x" * 500, "duration_s": 5},
        ]})
        ui_source = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn('caption.setAttribute("maxlength", "500")', ui_source)
        with self.assertRaisesRegex(ValueError, "500"):
            self.app.save_storyboard(self.project_id, {"title": "Limit", "scenes": [
                {"photo_id": self.ids[0], "caption": "x" * 501, "duration_s": 5},
            ]})

    def test_creator_save_normalizes_whitespace_caption_and_previews_a_visual_breath(self):
        saved = self.app.save_storyboard(self.project_id, {"title": "Oddech", "scenes": [
            {"photo_id": self.ids[0], "caption": " \t\n" * 167, "duration_s": 5},
        ]})
        self.assertEqual(saved["scenes"][0]["caption"], "")
        self.assertEqual(saved["scenes"][0]["duration_s"], 5.0)
        preview = (self.project / "storyboard_preview.html").read_text(encoding="utf-8")
        self.assertIn("[bez napisu — oddech wizualny]", preview)

    def test_make_story_uses_empty_title_without_storyboard_fallback(self):
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        script = compact(compact_script(page))
        self.assertIn('title:$("filmTitle").value.trim(),force:true', script)
        self.assertNotIn('title:$("filmTitle").value.trim()||$("storyboardTitle").value', script)
        self.assertIn('title:$("storyboardTitle").value.trim(),force:true', script)

    def test_download_stream_disconnect_is_ignored_without_error_body(self):
        path = self.root / "download.mp4"
        path.write_bytes(b"data")
        for connection_error in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            handler = Mock()
            handler.wfile.write.side_effect = connection_error()
            _send_download_response(handler, path, "video.mp4")
            sent_headers = [call.args for call in handler.send_header.call_args_list]
            for header in ("X-Content-Type-Options", "Cache-Control", "Referrer-Policy"):
                self.assertIn(header, [args[0] for args in sent_headers])
            handler.send_error.assert_not_called()

    def test_mp4_download_is_an_attachment_with_safe_filename(self):
        (self.project / "output_final.mp4").write_bytes(b"mock mp4")
        self.write_json("storyboard.json", {"title": "Wakacje: Łódź / 2026", "scenes": [
            {"photo_id": self.ids[0], "caption": "", "duration_s": 5},
        ]})
        request = Request(self.base + f"/api/projects/{self.project_id}/download?profile=final", headers={"X-Creator-Token": self.token})
        with urlopen(request, timeout=4) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers.get("Content-Type"), "video/mp4")
            self.assertEqual(response.headers.get("X-Content-Type-Options"), "nosniff")
            self.assertEqual(response.headers.get("Cache-Control"), "no-store")
            self.assertEqual(response.headers.get("Referrer-Policy"), "no-referrer")
            disposition = response.headers.get("Content-Disposition", "")
            self.assertIn("attachment", disposition)
            # No project name is stored in this fixture, so the project slug is used.
            self.assertIn('filename="sample-trip_final.mp4"', disposition)
            self.assertEqual(response.read(), b"mock mp4")
        with self.assertRaises(HTTPError) as invalid:
            request = Request(self.base + f"/api/projects/{self.project_id}/download?profile=../../etc/passwd", headers={"X-Creator-Token": self.token})
            urlopen(request, timeout=4)
        try:
            self.assertEqual(invalid.exception.code, 400)
        finally:
            invalid.exception.close()

    def test_alternative_thumbnails_open_lightbox_without_action_click_bubbling(self):
        status, _content_type, page = self.request("/")
        self.assertEqual(status, 200)
        html = page.decode("utf-8")
        script = compact_script(html)
        self.assertIn(".alt-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr))", compact_style(html))
        self.assertRegex(script, r"function\s+openLightbox\s*\(")
        self.assertRegex(script, r"function\s+closePhotoLightbox\s*\(")
        for marker in ("lightboxPrimaryAction", "lightboxSecondaryAction", "replaceAlternative", "addPhotoToStoryboard"):
            self.assertIn(marker, script)
        for marker in (
            'id="lightboxVideo"', 'controls', 'preload="metadata"',
            "media.media_type === \"video\"", "Otwórz w systemowym odtwarzaczu",
            "lightboxVideo.pause()", 'removeAttribute("src")',
            "videoOnlyFields", "updateVideoSceneCard(operation.index)",
            'querySelector(".video-clip-from")', 'querySelector(".video-clip-to")',
            "video-selected-span", "video-audio-select", "refreshFilmSummary()",
            "Okno w oknie", "lightboxPipButton", "video.requestPictureInPicture()", "document.exitPictureInPicture()",
            "Koniec musi być późniejszy niż początek",
        ):
            self.assertIn(marker, html)
        self.assertIn("Otwórz w systemowej przeglądarce zdjęć", html)
        self.assertIn(compact('if (updateInPlace) updateVideoSceneCard(operation.index); else renderEditor(project.storyboard);'), compact(script))
        self.assertNotIn('visual.addEventListener("timeupdate"', script)
        self.assertNotIn('visual.addEventListener("play"', script)
        self.assertIn('visual.addEventListener("loadedmetadata"', script)
        update_helper = re.search(r"function updateVideoSceneCard\(index\) \{(.*?)\n      \}", script, re.S)
        self.assertIsNotNone(update_helper)
        self.assertNotIn("renderEditor", update_helper.group(1))
        self.assertNotIn("innerHTML", update_helper.group(1))
        self.assertIn("scroll-margin-top: 92px", html)

    def test_original_photo_path_and_system_open_endpoint(self):
        path = self.app.original_photo_path(self.project_id, self.ids[0])
        self.assertEqual(path, (self.root / "photos" / "day" / "0.jpg").resolve())
        with patch.object(self.app, "open_original_media") as open_media:
            status, _content_type, body = self.request(f"/api/projects/{self.project_id}/open-original", data={"photo_id": self.ids[1]})
        self.assertEqual(status, 200)
        open_media.assert_called_once_with(self.project_id, self.ids[1])

    def test_system_open_accepts_video_and_reports_launcher_oserror(self):
        video_id, video_path = self._add_video_media()
        self.assertEqual(self.app.original_media_path(self.project_id, video_id), video_path.resolve())
        with patch("photo_inventory.creator_web.sys.platform", "win32"), patch("photo_inventory.creator_web.os.startfile", create=True) as launcher:
            status, _content_type, body = self.request(f"/api/projects/{self.project_id}/open-original", data={"photo_id": video_id})
        self.assertEqual(status, 200, body.decode("utf-8"))
        launcher.assert_called_once_with(str(video_path.resolve()))

        with patch("photo_inventory.creator_web.sys.platform", "win32"), patch(
            "photo_inventory.creator_web.os.startfile", create=True, side_effect=OSError("no association")
        ):
            status, _content_type, body = self.request(f"/api/projects/{self.project_id}/open-original", data={"photo_id": video_id})
        self.assertEqual(status, 400)
        self.assertIn("sprawdź skojarzenie plików .mp4 w Windows", json.loads(body)["error"])

        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        next(item for item in manifest["photos"] if item["photo_id"] == video_id)["relative_path"] = "../outside.mp4"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "ścieżka"):
            self.app.original_media_path(self.project_id, video_id)

    def test_active_project_job_blocks_edits_and_parallel_api_jobs_with_409(self):
        gate = threading.Event()
        job_id = self.app._start_job("Render", lambda _progress: (gate.wait(4), {"ok": True})[1], project_id=self.project_id)
        try:
            deadline = time.monotonic() + 2
            while self.app.job(job_id)["status"] != "running" and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(self.app.project(self.project_id)["busy"])
            requests = [
                (f"/api/project/{self.project_id}/state", {"notes": "Zmiana"}),
                (f"/api/project/{self.project_id}/scene", {"action": "update", "index": 0, "caption": "Zmiana"}),
                (f"/api/project/{self.project_id}/storyboard", {"feedback": "Popraw to"}),
            ]
            for path, data in requests:
                status, _content_type, body = self.request(path, data=data)
                self.assertEqual(status, 409, body.decode("utf-8"))
                self.assertIn("Trwa generowanie filmu", body.decode("utf-8"))
        finally:
            gate.set()
        self.assertEqual(self.wait_job(job_id)["status"], "done")
        self.assertFalse(self.app.project(self.project_id)["busy"])

    def test_active_vision_index_reports_specific_busy_reason_and_rejects_rescan(self):
        gate = threading.Event()
        job_id = self.app._start_job(
            "Indeksowanie", lambda _progress: (gate.wait(4), {"ok": True})[1],
            project_id=self.project_id, job_type="vision_index",
        )
        try:
            deadline = time.monotonic() + 2
            while self.app.job(job_id)["status"] != "running" and time.monotonic() < deadline:
                time.sleep(.01)
            project = self.app.project(self.project_id)
            self.assertTrue(project["busy"])
            self.assertEqual(project["active_job_id"], job_id)
            self.assertIn("indeksowanie zdjęć", project["busy_message"])
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/rescan", data={})
            self.assertEqual(status, 409)
            self.assertIn("indeksowanie zdjęć", json.loads(body)["error"])
        finally:
            gate.set()
        self.assertEqual(self.wait_job(job_id)["status"], "done")
        self.assertFalse(self.app.project(self.project_id)["busy"])

    def _add_video_media(self, *, duration=240.0, has_audio=True, suffix=".mp4"):
        video_path = self.root / "photos" / f"clip{suffix}"
        video_path.write_bytes(bytes(range(256)) * 8)
        video_id = "000000000003"
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        manifest["photos"].append({
            "photo_id": video_id, "media_type": "video", "relative_path": video_path.name,
            "duration_s": duration, "width": 1920, "height": 1080, "fps": 30,
            "has_audio": has_audio, "preview_path": f"previews/{video_id}.jpg",
        })
        (self.project / "previews" / f"{video_id}.jpg").write_bytes((self.project / "previews" / f"{self.ids[0]}.jpg").read_bytes())
        self.write_json("manifest.json", manifest)
        return video_id, video_path

    def test_video_scenes_allow_repeated_ids_long_clips_and_force_muted_without_audio(self):
        video_id, _path = self._add_video_media(duration=240.0, has_audio=False)
        saved = self.app.save_storyboard(self.project_id, {"title": "Video", "scenes": [
            {"scene_type": "video", "photo_id": video_id, "clip_start_s": 0, "clip_end_s": 180,
             "duration_s": 180, "video_audio": "on", "caption": "must disappear"},
            {"scene_type": "video", "photo_id": video_id, "clip_start_s": 190, "clip_end_s": 240,
             "duration_s": 50, "video_audio": "muted", "caption": "also empty"},
        ]})
        self.assertEqual([scene["photo_id"] for scene in saved["scenes"]], [video_id, video_id])
        self.assertEqual(saved["scenes"][0]["duration_s"], 180)
        self.assertEqual(saved["scenes"][0]["video_audio"], "muted")
        self.assertEqual(saved["scenes"][0]["caption"], "")
        self.assertEqual(saved["scenes"][1]["caption"], "")
        with self.assertRaises(ValueError):
            self.app.save_storyboard(self.project_id, {"title": "Bad", "scenes": [
                {"scene_type": "video", "photo_id": video_id, "clip_start_s": 239.5, "clip_end_s": 240,
                 "duration_s": 0.5},
            ]})

    def test_yellow_alternative_replacement_creates_complete_muted_video_scene(self):
        video_id, _path = self._add_video_media(duration=30.0, has_audio=True)
        status, _content_type, body = self.request(f"/api/project/{self.project_id}/scene", data={
            "action": "replace-video", "index": 0, "photo_id": video_id,
            "clip_start_s": 4.0, "clip_end_s": 10.0,
        })
        self.assertEqual(status, 200)
        scene = json.loads(body)["storyboard"]["scenes"][0]
        self.assertEqual(scene["scene_type"], "video")
        self.assertEqual(scene["photo_id"], video_id)
        self.assertEqual((scene["clip_start_s"], scene["clip_end_s"], scene["duration_s"]), (4.0, 10.0, 6.0))
        self.assertEqual(scene["caption"], "")
        self.assertEqual(scene["facts_used"], [])
        self.assertEqual(scene["video_audio"], "muted")

    def test_storyboard_field_warnings_are_preserved_and_nonblocking(self):
        warning = {"field": "caption", "message": "Lokalizacji Oman nie da się potwierdzić wyłącznie z pikseli."}
        saved = self.app.save_storyboard(self.project_id, {"title": "Oman", "scenes": [
            {"scene_type": "photo", "photo_id": self.ids[0], "caption": "Oman", "duration_s": 4,
             "uncertain": True, "warnings": [warning]},
        ]})
        self.assertEqual(saved["scenes"][0]["warnings"], [warning])
        persisted = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual(persisted["scenes"][0]["warnings"][0]["field"], "caption")
        self.assertEqual(self.app.project(self.project_id)["storyboard"]["scenes"][0]["warnings"], [warning])

    def test_project_list_counts_unique_photo_and_video_ids(self):
        video_id, _path = self._add_video_media()
        self.app.save_storyboard(self.project_id, {"title": "Mixed", "scenes": [
            {"scene_type": "photo", "photo_id": self.ids[0], "caption": "", "duration_s": 5},
            {"scene_type": "video", "photo_id": video_id, "clip_start_s": 0, "clip_end_s": 5, "duration_s": 5},
            {"scene_type": "video", "photo_id": video_id, "clip_start_s": 10, "clip_end_s": 15, "duration_s": 5},
            {"scene_type": "title_card", "photo_id": None, "caption": "Rozdział", "duration_s": 2},
        ]})
        listed = next(item for item in self.app.list_projects() if item["project_id"] == self.project_id)
        self.assertEqual(listed["total_photo_count"], 3)
        self.assertEqual(listed["used_photo_count"], 2)

    def test_video_original_endpoint_streams_single_ranges_and_ignores_multirange(self):
        video_id, path = self._add_video_media()
        expected = path.read_bytes()
        status, content_type, body, headers = self.request(
            f"/api/projects/{self.project_id}/original/{video_id}", return_headers=True,
        )
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "video/mp4")
        self.assertEqual(body, expected)
        self.assertEqual(headers.get("Accept-Ranges"), "bytes")
        self.assertEqual(int(headers.get("Content-Length")), len(expected))

        for range_header, start, end in (("bytes=10-", 10, len(expected) - 1),
                                         ("bytes=10-19", 10, 19),
                                         ("bytes=-7", len(expected) - 7, len(expected) - 1)):
            with self.subTest(range=range_header):
                status, _type, body, headers = self.request(
                    f"/api/projects/{self.project_id}/original/{video_id}",
                    headers={"Range": range_header}, return_headers=True,
                )
                self.assertEqual(status, 206)
                self.assertEqual(body, expected[start:end + 1])
                self.assertEqual(headers.get("Content-Range"), f"bytes {start}-{end}/{len(expected)}")
                self.assertEqual(int(headers.get("Content-Length")), end - start + 1)

        status, _type, body = self.request(
            f"/api/projects/{self.project_id}/original/{video_id}",
            headers={"Range": "bytes=0-10, 20-30"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, expected)
        status, _type, _body, headers = self.request(
            f"/api/projects/{self.project_id}/original/{video_id}",
            headers={"Range": "bytes=999999-"}, return_headers=True,
        )
        self.assertEqual(status, 416)
        self.assertEqual(headers.get("Content-Range"), f"bytes */{len(expected)}")

    def test_streaming_response_quietly_handles_aborted_client(self):
        _video_id, path = self._add_video_media()
        handler = object.__new__(self.server.RequestHandlerClass)
        handler.headers = {}
        handler.wfile = Mock()
        handler.wfile.write.side_effect = ConnectionAbortedError("client cancelled")
        handler.send_response = Mock()
        handler.send_header = Mock()
        handler.end_headers = Mock()
        self.server.RequestHandlerClass.send_media_file(handler, path)
        handler.send_response.assert_called_once_with(200)
        handler.wfile.write.assert_called_once()

    def test_delete_project_endpoint_keeps_source_photos_and_rejects_traversal(self):
        original = self.root / "photos" / "day" / "0.jpg"
        self.assertTrue(original.is_file())
        internal_link = self.project / "external-source-link"
        try:
            internal_link.symlink_to(self.root / "photos", target_is_directory=True)
        except (OSError, NotImplementedError):
            pass
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}", method="DELETE",
        )
        self.assertEqual(status, 200, body.decode("utf-8"))
        self.assertFalse(self.project.exists())
        self.assertTrue(original.is_file(), "Deleting project data must never touch source photos")

        status, _content_type, body = self.request("/api/project/%2E%2E", method="DELETE")
        self.assertEqual(status, 400)
        self.assertTrue(original.is_file())

    def test_delete_project_rejects_active_jobs_and_symlink_targets(self):
        gate = threading.Event()
        job_id = self.app._start_job(
            "Analiza", lambda _progress: (gate.wait(4), {"ok": True})[1],
            project_id=self.project_id,
        )
        try:
            deadline = time.monotonic() + 2
            while self.app.job(job_id)["status"] != "running" and time.monotonic() < deadline:
                time.sleep(.01)
            status, _content_type, body = self.request(
                f"/api/project/{self.project_id}", method="DELETE",
            )
            self.assertEqual(status, 409)
            self.assertIn("Trwa generowanie filmu", json.loads(body)["error"])
            self.assertTrue(self.project.is_dir())
        finally:
            gate.set()
        self.assertEqual(self.wait_job(job_id)["status"], "done")

        external = self.root / "protected-source"
        external.mkdir()
        (external / "keep.txt").write_text("safe", encoding="utf-8")
        alias = self.app.project_root / "linked-project"
        try:
            alias.symlink_to(external, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("Symlink creation is not permitted on this platform")
        status, _content_type, body = self.request("/api/project/linked-project", method="DELETE")
        self.assertEqual(status, 400)
        self.assertTrue((external / "keep.txt").is_file())

    def test_list_projects_includes_safe_metadata_and_sorts_by_created_at(self):
        old_date = "2025-11-05T08:15:00+00:00"
        self.write_json("manifest.json", {
            "project_id": self.project_id,
            "source_root": str(self.root / "detached-drive" / "old-trip"),
            "photos": [{"photo_id": self.ids[0]}, {"photo_id": self.ids[1]}],
            "summary": {"scanned_at": old_date},
        })
        self.write_json("storyboard.json", {"scenes": [
            {"photo_id": self.ids[0], "caption": "legacy photo"},
            {"scene_type": "title_card", "photo_id": None, "caption": "Section"},
            {"scene_type": "photo", "photo_id": self.ids[1], "caption": "photo"},
        ]})

        newer = self.app.project_root / "newer-trip"
        newer.mkdir()
        (newer / "manifest.json").write_text(json.dumps({
            "project_id": "newer-trip", "source_root": r"Z:\Missing drive\trip",
            "photos": [{"photo_id": "100000000001"}],
            "summary": {"scanned_at": "2026-12-12T10:30:00+00:00"},
        }), encoding="utf-8")
        (newer / "creator_state.json").write_text(json.dumps({
            "schema_version": "creator-state-v1",
            "state": {"project_name": "Nowszy", "created_at": "2026-12-12T10:31:00+00:00"},
        }), encoding="utf-8")
        (newer / "storyboard.json").write_text(json.dumps({"scenes": [
            {"scene_type": "title_card", "photo_id": None, "caption": "Intro"},
        ]}), encoding="utf-8")
        # File timestamps come from a coarse clock, so files written in the same tick would tie.
        # Make the newer project's activity explicitly later.
        later = time.time() + 60
        for path in newer.iterdir():
            os.utime(path, (later, later))

        listed = self.app.list_projects()
        self.assertEqual([item["project_id"] for item in listed[:2]], ["newer-trip", self.project_id])
        recent, legacy = listed[:2]
        self.assertEqual(recent["used_photo_count"], 0)
        self.assertEqual(recent["total_photo_count"], 1)
        self.assertEqual(recent["source_root"], r"Z:\Missing drive\trip")
        self.assertEqual(recent["created_at"], "2026-12-12T10:31:00+00:00")
        self.assertEqual(recent["group_key"], "2026-12")
        self.assertEqual(legacy["used_photo_count"], 2)
        self.assertEqual(legacy["total_photo_count"], 2)
        self.assertEqual(legacy["source_root"], str(self.root / "detached-drive" / "old-trip"))
        self.assertEqual(legacy["created_at"], old_date)

    def test_legacy_project_without_any_date_uses_folder_timestamp(self):
        item = next(project for project in self.app.list_projects() if project["project_id"] == self.project_id)
        parsed = datetime.fromisoformat(item["created_at"])
        self.assertIsNotNone(parsed.tzinfo)
        self.assertRegex(item["group_key"], r"^\d{4}-\d{2}$")

    def test_open_source_folder_uses_manifest_path_and_handles_missing_or_offline_drives(self):
        opened = []
        self.app.source_folder_opener = opened.append
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}/open-source-folder",
            data={"source_root": str(self.root)},
        )
        self.assertEqual(status, 200, body.decode("utf-8"))
        self.assertEqual(opened, [(self.root / "photos").resolve()])

        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        manifest["source_root"] = str(self.root / "missing-source")
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}/open-source-folder", data={},
        )
        self.assertEqual(status, 400)
        self.assertIn("dysk", json.loads(body)["error"].lower())
        self.assertEqual(len(opened), 1)

        manifest["source_root"] = r"Z:\Offline\Trip"
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with patch("photo_inventory.creator_web.os.path.exists", side_effect=PermissionError("offline drive")):
            status, _content_type, body = self.request(
                f"/api/project/{self.project_id}/open-source-folder", data={},
            )
        self.assertEqual(status, 400)
        self.assertIn(r"Z:\Offline\Trip", json.loads(body)["error"])

        symlink_path = self.root / "source-link"
        try:
            symlink_path.symlink_to(self.root / "photos", target_is_directory=True)
        except (OSError, NotImplementedError):
            return
        manifest["source_root"] = str(symlink_path)
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}/open-source-folder", data={},
        )
        self.assertEqual(status, 400)
        self.assertEqual(len(opened), 1)

    def test_open_folder_uses_final_render_and_falls_back_to_project_dir(self):
        (self.project / "output_final.mp4").write_bytes(b"final")
        with patch("photo_inventory.creator_web.sys.platform", "win32"), patch("photo_inventory.creator_web.subprocess.Popen") as opener:
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/open-folder", data={"profile": "final"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["output_name"], "output_final.mp4")
        self.assertEqual(opener.call_args.args[0][:2], ["explorer.exe", "/select,"])
        self.assertTrue(opener.call_args.args[0][2].endswith("output_final.mp4"))
        (self.project / "output_final.mp4").unlink()
        with patch.object(self.app, "open_project_path") as opener:
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/open-folder", data={"profile": "final"})
        self.assertEqual(status, 200)
        self.assertIsNone(json.loads(body)["output_name"])
        opener.assert_called_once_with(self.project_id)

    def test_open_video_prefers_last_rendered_final_over_draft_profile(self):
        (self.project / "output_final.mp4").write_bytes(b"final")
        (self.project / "output_draft.mp4").write_bytes(b"draft")
        (self.project / ".creator_last_output").write_text("output_final.mp4", encoding="utf-8")
        with patch.object(self.app, "open_project_path") as opener:
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/open-video", data={"profile": "draft"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["output_name"], "output_final.mp4")
        opener.assert_called_once_with(self.project_id, "output_final.mp4")

    def test_background_ai_and_render_jobs_report_completion(self):
        with patch("photo_inventory.ai.pipeline.run_describe", return_value={"completed_count": 1}), patch("photo_inventory.render.run_render") as render:
            describe_id = self.app.start_ai_job(self.project_id, "describe", {})
            self.assertEqual(self.wait_job(describe_id)["status"], "done")
            output = self.project / "output_draft.mp4"
            output.write_bytes(b"mock mp4")
            render.return_value = {"output": str(output), "duration_s": 50}
            render_id = self.app.start_ai_job(self.project_id, "render", {"profile": "draft"})
            job = self.wait_job(render_id)
            self.assertEqual(job["status"], "done", job.get("message"))
            self.assertEqual(job["result"]["duration_s"], 50)
            self.assertEqual((self.project / ".creator_last_output").read_text(encoding="utf-8"), "output_draft.mp4")
            render.assert_called_once()

    def test_background_errors_mask_keys_and_explain_quota(self):
        secret = "creator-private-key-123456"
        self.app.secret_path.write_text(json.dumps({"GEMINI_API_KEY": secret}), encoding="utf-8")
        leaked = self.app._start_job("Test", lambda _progress: (_ for _ in ()).throw(RuntimeError(f"bad request {secret}")))
        error = self.wait_job(leaked)["message"]
        self.assertNotIn(secret, error)
        quota = self.app._start_job("Test", lambda _progress: (_ for _ in ()).throw(RuntimeError("429 RESOURCE_EXHAUSTED daily limit")))
        quota_error = self.wait_job(quota)["message"]
        self.assertIn("dzienny limit", quota_error)
        self.assertIn("Ustawienia", quota_error)

    def test_server_is_loopback_only_and_api_requires_token(self):
        with self.assertRaises(ValueError):
            create_server(self.app, "0.0.0.0", 0)
        status, _type, _body = self.request("/api/projects", token="bad")
        self.assertEqual(status, 403)
        status, content_type, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", content_type)
        self.assertIn("Kreator filmów".encode(), body)
        self.assertIn(self.token.encode(), body)
        self.assertNotIn(b"__TOKEN__", body)

    def test_title_cards_save_edit_reorder_and_render_as_editor_controls(self):
        inserted = self.app.edit_scene(self.project_id, {"action": "add-title-card", "index": 0})["storyboard"]
        self.assertEqual(inserted["scenes"][1]["scene_type"], "title_card")
        self.assertIsNone(inserted["scenes"][1]["photo_id"])
        self.assertEqual(inserted["scenes"][1]["duration_s"], 2.5)
        self.app.edit_scene(self.project_id, {"action": "update", "index": 1, "caption": "Nowy\ndzień", "duration_s": 3.5})
        self.app.edit_scene(self.project_id, {"action": "add-title-card", "index": 1})
        saved = json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))
        self.assertEqual([scene.get("scene_type", "photo") for scene in saved["scenes"]], ["photo", "title_card", "title_card"])
        self.assertEqual(saved["scenes"][1]["caption"], "Nowy\ndzień")
        self.assertEqual(saved["scenes"][1]["duration_s"], 3.5)
        used = self.app._resolve_used_photo_ids(self.project, {photo_id: {} for photo_id in self.ids}, None)
        self.assertEqual(used, {self.ids[0]})
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn("+ Plansza poniżej", page)
        self.assertIn('buttons.push(["Inne ujęcia z tego momentu", "alternatives"])', page)
        self.assertIn('scene_type || "photo"', page)


    def _start_rescan_http(self):
        status, _content_type, body = self.request(
            f"/api/project/{self.project_id}/rescan", data={},
        )
        self.assertEqual(status, 200, body.decode("utf-8", "replace"))
        result = json.loads(body)
        self.assertIn("job_id", result)
        return self.wait_job(result["job_id"])

    def test_rescan_adds_photo_and_video_without_touching_existing_project_assets(self):
        self.app.save_project_state(self.project_id, {"notes": "Zmiana ustawień bez klipów."})
        raw_state = json.loads((self.project / "creator_state.json").read_text(encoding="utf-8"))["state"]
        self.assertNotIn("ai_include_videos", raw_state, "Do not persist a hidden false before clips exist")
        new_photo = self.root / "photos" / "day" / "new.jpg"
        Image.new("RGB", (90, 60), (150, 70, 40)).save(new_photo)
        new_video = self.root / "photos" / "day" / "new.mp4"
        new_video.write_bytes(b"offline fake video")
        preview_before = (self.project / "previews" / f"{self.ids[0]}.jpg").read_bytes()
        storyboard_before = (self.project / "storyboard.json").read_bytes()
        moments_before = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))
        moments_before["vision_photo_ids"] = [self.ids[0], self.ids[1]]
        moments_before["moment_gap_minutes"] = 75
        (self.project / "moments.json").write_text(json.dumps(moments_before), encoding="utf-8")
        vision_notes = self.project / "vision_notes.json"
        vision_notes.write_text('{"photos":{"kept":{"caption":"zachowaj"}}}', encoding="utf-8")
        notes_before = vision_notes.read_bytes()
        video_id = hashlib.sha256(new_video.read_bytes()).hexdigest()[:12]

        def mock_video_preview(_source, target, **_kwargs):
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 30), (40, 80, 120)).save(target, format="JPEG")
            return "ready", None

        with (
            patch("photo_inventory.project_scan.shutil.which", side_effect=lambda name: f"/mock/{name}"),
            patch("photo_inventory.project_scan._probe_video", return_value={
                "duration_s": 4.0, "width": 640, "height": 360, "fps": 30.0,
                "has_audio": True, "taken_at": "2024-01-02T10:00:00",
            }) as probe,
            patch("photo_inventory.project_scan._write_video_preview", side_effect=mock_video_preview) as preview,
        ):
            job = self._start_rescan_http()
        self.assertEqual(job["status"], "done", job)
        stats = job["result"]
        self.assertEqual(stats["added_videos"], 1)
        self.assertEqual(stats["added_photos"], 1)
        self.assertEqual(stats["total_count"], 4)
        self.assertIn("dodano 1 klip wideo i 1 zdjęcie", stats["summary"])
        probe.assert_called_once()
        preview.assert_called_once()
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        records = {item["relative_path"]: item for item in manifest["photos"]}
        self.assertEqual(records["day/0.jpg"]["photo_id"], self.ids[0])
        self.assertEqual(records["day/1.jpg"]["photo_id"], self.ids[1])
        self.assertEqual(records["day/new.mp4"]["photo_id"], video_id)
        self.assertEqual(records["day/new.mp4"]["taken_at"], "2024-01-02T10:00:00")
        self.assertNotIn("taken_at_provenance", records["day/new.mp4"])
        self.assertEqual((self.project / "previews" / f"{self.ids[0]}.jpg").read_bytes(), preview_before)
        self.assertEqual((self.project / "storyboard.json").read_bytes(), storyboard_before)
        self.assertEqual(vision_notes.read_bytes(), notes_before)
        moments = json.loads((self.project / "moments.json").read_text(encoding="utf-8"))
        self.assertIn(video_id, moments["photo_to_moment"])
        self.assertEqual(moments["moment_gap_minutes"], 75)
        self.assertEqual(moments["vision_photo_ids"], self.ids)
        refreshed_state = self.app.project(self.project_id)["state"]
        self.assertTrue(refreshed_state["ai_include_videos"], "A newly discovered clip enables the legacy default")
        groups = self.app.photo_groups(self.project_id)
        self.assertIn(video_id, {photo["photo_id"] for photo in groups["photos"]})
        self.app.save_storyboard(self.project_id, {"title": "Wyjazd", "scenes": [{
            "scene_type": "video", "photo_id": video_id, "caption": "Nowy klip",
            "clip_start_s": 0, "clip_end_s": 2, "duration_s": 2, "video_audio": "on",
        }]})
        self.assertEqual(json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))["scenes"][0]["photo_id"], video_id)

    def test_rescan_resolves_aware_video_time_from_current_scan_photo_offset(self):
        offset_photo = self.root / "photos" / "day" / "offset.jpg"
        Image.new("RGB", (80, 50), (70, 110, 150)).save(offset_photo)
        video_path = self.root / "photos" / "day" / "aware.mp4"
        video_path.write_bytes(b"synthetic aware video")
        candidate = _VideoTimeCandidate(
            datetime.fromisoformat("2026-06-01T10:00:00Z"), "creation_time", "aware_creation_time",
        )

        def inspect_photo(path, *_args):
            has_offset = path.name == "offset.jpg"
            return {
                "dimensions": {"width_px": 80, "height_px": 50},
                "exif_orientation": 1,
                "orientation": "landscape",
                "exif_datetime": {
                    "value": "2026:06:01 11:00:00" if has_offset else None,
                    "timezone": "+01:00" if has_offset else None,
                },
                "gps": {"status": "brak"},
                "read_status": "ok",
                "read_error": None,
            }

        def mock_video_preview(_source, target, **_kwargs):
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 30), (40, 80, 120)).save(target, format="JPEG")
            return "ready", None

        with (
            patch("photo_inventory.project_scan.shutil.which", side_effect=lambda name: f"/mock/{name}"),
            patch("photo_inventory.project_scan.core._inspect_photo", side_effect=inspect_photo),
            patch("photo_inventory.project_scan._probe_video", return_value={
                "duration_s": 4.0, "width": 640, "height": 360, "fps": 30.0,
                "has_audio": False, "taken_at": "2026-06-01T10:00:00",
                "_time_candidate": candidate,
            }),
            patch("photo_inventory.project_scan._write_video_preview", side_effect=mock_video_preview),
        ):
            job = self._start_rescan_http()

        self.assertEqual(job["status"], "done", job)
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        video = next(item for item in manifest["photos"] if item.get("relative_path") == "day/aware.mp4")
        self.assertEqual(video["taken_at"], "2026-06-01T11:00:00+01:00")
        self.assertEqual(video["taken_at_provenance"]["resolution"], "window_photo_offset")
        self.assertEqual(video["taken_at_provenance"]["applied_offset"], "+01:00")
        self.assertEqual(video["taken_at_provenance"]["filename_check"], "n/d")
        self.assertFalse(any(
            warning.startswith("Kontrola czasu klipów:")
            for warning in manifest["warnings"]
        ))

    def test_rescan_preserves_explicit_video_opt_out(self):
        old_video = self.root / "photos" / "day" / "old.mp4"
        old_video.write_bytes(b"existing video")
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["photos"].append({
            "photo_id": "abcdef123456", "relative_path": "day/old.mp4", "media_type": "video",
            "duration_s": 4.0, "width": 640, "height": 360, "has_audio": False,
        })
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        self.app.save_project_state(self.project_id, {"ai_include_videos": False})
        (self.root / "photos" / "day" / "new.mp4").write_bytes(b"new video")

        def mock_video_preview(_source, target, **_kwargs):
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (40, 30), (40, 80, 120)).save(target, format="JPEG")
            return "ready", None

        with (
            patch("photo_inventory.project_scan.shutil.which", side_effect=lambda name: f"/mock/{name}"),
            patch("photo_inventory.project_scan._probe_video", return_value={
                "duration_s": 4.0, "width": 640, "height": 360, "fps": 30.0,
                "has_audio": False, "taken_at": "2024-01-02T10:00:00",
            }),
            patch("photo_inventory.project_scan._write_video_preview", side_effect=mock_video_preview),
        ):
            job = self._start_rescan_http()
        self.assertEqual(job["status"], "done", job)
        self.assertEqual(job["result"]["added_videos"], 1)
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        new_video = next(item for item in manifest["photos"] if item.get("relative_path") == "day/new.mp4")
        self.assertEqual(new_video["taken_at"], "2024-01-02T10:00:00")
        self.assertNotIn("taken_at_provenance", new_video)
        self.assertFalse(self.app.project(self.project_id)["state"]["ai_include_videos"])

    def test_rescan_preserves_missing_storyboard_media_and_reports_warning(self):
        source_photo = self.root / "photos" / "day" / "0.jpg"
        source_photo.unlink()
        (self.root / "photos" / "day" / "1.jpg").unlink()
        job = self._start_rescan_http()
        self.assertEqual(job["status"], "done", job)
        self.assertGreater(job["result"]["missing_referenced_count"], 0)
        self.assertEqual(job["result"]["removed_count"], 1)
        manifest = json.loads((self.project / "manifest.json").read_text(encoding="utf-8"))
        self.assertIn(self.ids[0], {item["photo_id"] for item in manifest["photos"]})
        self.assertIn("zachowano je w projekcie", job["result"]["summary"])
        project = self.app.project(self.project_id)
        self.assertEqual(project["photo_count"], 1)

    def test_rescan_missing_source_and_oserror_leave_manifest_unchanged(self):
        manifest_path = self.project / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["source_root"] = str(self.root / "unavailable-drive")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        before = manifest_path.read_bytes()
        job = self._start_rescan_http()
        self.assertEqual(job["status"], "error")
        self.assertIn("dysk", job["message"].lower())
        self.assertEqual(manifest_path.read_bytes(), before)

        manifest["source_root"] = str(self.root / "photos")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        before_oserror = manifest_path.read_bytes()
        with patch("photo_inventory.creator_web._path_has_link_component", side_effect=OSError("offline")):
            job = self._start_rescan_http()
        self.assertEqual(job["status"], "error")
        self.assertIn("dysk", job["message"].lower())
        self.assertEqual(manifest_path.read_bytes(), before_oserror)

    def test_rescan_rejects_busy_project_and_page_exposes_control(self):
        with self.app._jobs_lock:
            self.app.active_project_jobs[self.project_id] = "existing-job"
        try:
            status, _content_type, body = self.request(f"/api/project/{self.project_id}/rescan", data={})
        finally:
            with self.app._jobs_lock:
                self.app.active_project_jobs.pop(self.project_id, None)
        self.assertEqual(status, 409)
        self.assertIn("Trwa", json.loads(body)["error"])
        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn("↻ Odśwież folder", page)
        self.assertIn("/rescan", page)
        self.assertIn("Dodaj zdjęcie lub wideo z folderu", page)


    def test_intro_and_outro_flags_defaults_save_and_render_config(self) -> None:
        # Legacy state without include_intro / include_outro defaults both to True
        self.write_json("creator_state.json", {"schema_version": "creator-state-v1", "state": {"include_credits": True}})
        status, _ctype, body = self.request(f"/api/project/{self.project_id}/state", data={})
        self.assertEqual(status, 200)
        loaded = json.loads(body)["state"]
        self.assertTrue(loaded["include_intro"])
        self.assertTrue(loaded["include_credits"])
        self.assertTrue(loaded["include_outro"])

        status, _ctype, body = self.request(
            f"/api/project/{self.project_id}/state",
            data={"include_intro": False, "include_credits": False, "include_outro": False},
        )
        self.assertEqual(status, 200)
        updated = json.loads(body)["state"]
        self.assertFalse(updated["include_intro"])
        self.assertFalse(updated["include_credits"])
        self.assertFalse(updated["include_outro"])

        self.app._write_project_render_files(self.project, updated)
        config_path = self.project / "creator_render_config.yaml"
        config_data = yaml.safe_load(config_path.read_text(encoding="utf-8"))["render"]
        self.assertFalse(config_data["include_intro"])
        self.assertFalse(config_data["include_credits"])
        self.assertFalse(config_data["include_outro"])

        page = (Path(__file__).parents[1] / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")
        self.assertIn("renderIncludeIntro", page)
        self.assertIn("renderIncludeCredits", page)
        self.assertIn("renderIncludeOutro", page)
        self.assertIn("Plansza początkowa (Intro)", page)
        self.assertIn("Plansza THE END", page)


class CreatorMergeHttpTests(unittest.TestCase):
    """HTTP-level tests for "Połącz filmy": sources, start validation and merged-file safety."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.app = CreatorApp(self.root)
        self.projects = self.app.project_root
        self.make_project("oman-cz1", "Oman — część 1", ["output_final.mp4"])
        self.make_project("oman-cz2", "Oman — część 2", ["output_draft.mp4", "output_final.mp4"])
        self.make_project("bez-filmu", "Bez filmu", [])
        self.server = create_server(self.app, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"
        self.token = self.server.creator_token
        self.merged = self.app.data_root / "merged_movies"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def make_project(self, slug, title, outputs):
        folder = self.projects / slug
        folder.mkdir(parents=True)
        (folder / "storyboard.json").write_text(json.dumps({"title": title, "scenes": []}), encoding="utf-8")
        for name in outputs:
            (folder / name).write_bytes(b"fake-mp4-" + name.encode())
        return folder

    def request(self, path, *, data=None, token=None, method=None, headers=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(self.base + path, data=body, method=method or ("POST" if data is not None else "GET"))
        if body is not None:
            request.add_header("Content-Type", "application/json")
        request.add_header("X-Creator-Token", self.token if token is None else token)
        for key, value in (headers or {}).items():
            request.add_header(key, value)
        try:
            with urlopen(request, timeout=4) as response:
                return response.status, dict(response.headers), response.read()
        except HTTPError as exc:
            try:
                return exc.code, dict(exc.headers), exc.read()
            finally:
                exc.close()

    def json_request(self, path, **kwargs):
        status, _headers, body = self.request(path, **kwargs)
        return status, json.loads(body or b"{}")

    def fake_probe(self, *, width=1920, height=1080):
        def probe(path, _ffprobe):
            return merge.VideoInfo(
                path=Path(path), size_bytes=Path(path).stat().st_size, duration_s=12.5, codec="h264",
                width=width, height=height, fps=25.0, pix_fmt="yuv420p",
                audio=merge.AudioInfo("aac", 48000, 2),
            )
        return probe

    def wait_job(self, job_id):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            job = self.app.job(job_id)
            if job["status"] in {"done", "error"}:
                return job
            time.sleep(0.01)
        self.fail("Background merge did not finish")

    def test_sources_list_rendered_mp4_and_skip_projects_without_output(self):
        with patch("photo_inventory.merge.require_ffmpeg_binaries", return_value=("ffmpeg", "ffprobe")), \
                patch("photo_inventory.merge.probe_video", side_effect=self.fake_probe(width=2560, height=1440)):
            status, data = self.json_request("/api/merge/sources")
        self.assertEqual(status, 200)
        ids = sorted((item["project_id"], item["variant"]) for item in data["sources"])
        self.assertEqual(ids, [("oman-cz1", "final"), ("oman-cz2", "draft"), ("oman-cz2", "final")])
        self.assertNotIn("bez-filmu", {item["project_id"] for item in data["sources"]})
        first = next(item for item in data["sources"] if item["project_id"] == "oman-cz1")
        self.assertEqual(first["project_title"], "Oman — część 1")
        self.assertEqual(first["resolution"], "1440p")
        self.assertEqual(first["duration_s"], 12.5)
        self.assertTrue(first["has_audio"])
        self.assertIn("size_mb", first)
        self.assertTrue(first["mtime"])
        self.assertEqual(data["merged"], [])
        self.assertTrue(data["ffmpeg_available"])

    def test_sources_degrade_gracefully_without_ffprobe(self):
        with patch("photo_inventory.merge.require_ffmpeg_binaries", side_effect=merge.MergeError("brak")):
            status, data = self.json_request("/api/merge/sources")
        self.assertEqual(status, 200)
        self.assertFalse(data["ffmpeg_available"])
        self.assertTrue(data["warnings"])
        self.assertEqual(len(data["sources"]), 3)
        self.assertIsNone(data["sources"][0]["resolution"])

    def test_start_rejects_invalid_requests_with_clear_errors(self):
        cases = {
            "pojedyncze źródło": {"sources": [{"project_id": "oman-cz1", "variant": "final"}], "output_name": "x"},
            "brak listy": {"output_name": "x"},
            "zła jakość": {"sources": [{"project_id": "oman-cz1", "variant": "ultra"}, {"project_id": "oman-cz2", "variant": "final"}], "output_name": "x"},
            "traversal w project_id": {"sources": [{"project_id": "../oman-cz1", "variant": "final"}, {"project_id": "oman-cz2", "variant": "final"}], "output_name": "x"},
            "brak filmu w projekcie": {"sources": [{"project_id": "bez-filmu", "variant": "final"}, {"project_id": "oman-cz2", "variant": "final"}], "output_name": "x"},
            "traversal w nazwie": {"sources": [{"project_id": "oman-cz1", "variant": "final"}, {"project_id": "oman-cz2", "variant": "final"}], "output_name": "../evil"},
        }
        for label, payload in cases.items():
            with self.subTest(label):
                status, data = self.json_request("/api/merge/start", data=payload)
                self.assertEqual(status, 400, data)
                self.assertTrue(data["error"])
        self.assertFalse(self.merged.exists() and any(self.merged.iterdir()))

    def test_start_refuses_existing_output_file_with_polish_message(self):
        self.merged.mkdir(parents=True)
        (self.merged / "Oman-calosc.mp4").write_bytes(b"old")
        payload = {"sources": [{"project_id": "oman-cz1", "variant": "final"}, {"project_id": "oman-cz2", "variant": "final"}], "output_name": "Oman-calosc"}
        status, data = self.json_request("/api/merge/start", data=payload)
        self.assertEqual(status, 400)
        self.assertIn("Plik `Oman-calosc.mp4` już istnieje. Wybierz inną nazwę lub usuń poprzedni.", data["error"])
        self.assertEqual((self.merged / "Oman-calosc.mp4").read_bytes(), b"old")

    def test_start_allows_repeated_parts_and_runs_background_job(self):
        def fake_merge(parts, output_path, *, ffmpeg, ffprobe):
            self.assertEqual([label.split(" (")[0] for label, _info in parts], ["Część 1", "Część 2", "Część 3"])
            self.assertIn("oman-cz1", parts[0][0])
            self.assertIn("oman-cz1", parts[2][0])
            output_path.write_bytes(b"merged")
            return merge.MergeResult(output_path=output_path, size_bytes=6, duration_s=37.5, part_count=len(parts), ffmpeg_stderr="")

        payload = {
            "sources": [
                {"project_id": "oman-cz1", "variant": "final"},
                {"project_id": "oman-cz2", "variant": "draft"},
                {"project_id": "oman-cz1", "variant": "final"},
            ],
            "output_name": "Oman-calosc",
        }
        with patch("photo_inventory.merge.require_ffmpeg_binaries", return_value=("ffmpeg", "ffprobe")), \
                patch("photo_inventory.merge.probe_video", side_effect=self.fake_probe()), \
                patch("photo_inventory.merge.merge_videos", side_effect=fake_merge):
            status, data = self.json_request("/api/merge/start", data=payload)
            self.assertEqual(status, 200, data)
            job = self.wait_job(data["job_id"])
        self.assertEqual(job["status"], "done", job.get("error"))
        self.assertEqual(job["result"]["output_name"], "Oman-calosc.mp4")
        self.assertEqual(job["result"]["part_count"], 3)
        self.assertTrue((self.merged / "Oman-calosc.mp4").is_file())
        # Merged files live beside the projects, never inside the projects directory.
        self.assertFalse((self.projects / "Oman-calosc.mp4").exists())

    def test_start_is_blocked_while_a_source_project_is_busy(self):
        self.app.active_project_jobs["oman-cz2"] = "some-render-job"
        payload = {"sources": [{"project_id": "oman-cz1", "variant": "final"}, {"project_id": "oman-cz2", "variant": "final"}], "output_name": "Busy"}
        status, data = self.json_request("/api/merge/start", data=payload)
        self.assertEqual(status, 409)
        self.assertIn("Trwa", data["error"])
        self.assertFalse((self.merged / "Busy.mp4").exists())
        self.app.active_project_jobs.pop("oman-cz2")

    def test_merged_file_open_download_and_delete_are_confined(self):
        self.merged.mkdir(parents=True)
        (self.merged / "ok.mp4").write_bytes(b"merged-content")
        outside = self.root / "secret.mp4"
        outside.write_bytes(b"do-not-touch")

        status, headers, body = self.request("/api/merge/files/ok.mp4/download")
        self.assertEqual(status, 200)
        self.assertEqual(body, b"merged-content")
        self.assertIn("ok.mp4", headers.get("Content-Disposition", ""))

        # Encoded traversal and symlinks are refused.
        status, _headers, _body = self.request("/api/merge/files/%2e%2e/download")
        self.assertEqual(status, 400)
        status, _data = self.json_request("/api/merge/files/..%2Fsecret.mp4/delete", data={})
        self.assertIn(status, (400, 404))
        self.assertTrue(outside.exists())

        # Missing or non-mp4 names are rejected too.
        status, _data = self.json_request("/api/merge/files/missing.mp4/delete", data={})
        self.assertEqual(status, 400)
        (self.merged / "notes.txt").write_text("x", encoding="utf-8")
        status, _data = self.json_request("/api/merge/files/notes.txt/delete", data={})
        self.assertEqual(status, 400)
        self.assertTrue((self.merged / "notes.txt").exists())

        # Never launch a real viewer: patch both the POSIX and the Windows opener.
        with patch("photo_inventory.creator_web.subprocess.Popen") as popen, \
                patch("photo_inventory.creator_web.os.startfile", create=True) as startfile:
            status, data = self.json_request("/api/merge/files/ok.mp4/open", data={})
        self.assertEqual(status, 200, data)
        self.assertTrue(popen.called or startfile.called)
        called = popen.call_args[0][0] if popen.called else startfile.call_args[0][0]
        self.assertIn(str((self.merged / "ok.mp4").resolve()), " ".join(called) if isinstance(called, list) else called)

        status, data = self.json_request("/api/merge/files/ok.mp4/delete", data={})
        self.assertEqual(status, 200)
        self.assertFalse((self.merged / "ok.mp4").exists())
        self.assertTrue(outside.exists())

    def test_symlinks_inside_merged_folder_are_refused(self):
        self.merged.mkdir(parents=True)
        outside = self.root / "secret.mp4"
        outside.write_bytes(b"do-not-touch")
        try:
            (self.merged / "link.mp4").symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            # Windows needs developer mode or the SeCreateSymbolicLink privilege.
            self.skipTest(f"System nie pozwala tworzyć symlinków: {exc}")
        status, _headers, _body = self.request("/api/merge/files/link.mp4/download")
        self.assertEqual(status, 400)
        status, _data = self.json_request("/api/merge/files/link.mp4/open", data={})
        self.assertEqual(status, 400)
        status, _data = self.json_request("/api/merge/files/link.mp4/delete", data={})
        self.assertEqual(status, 400)
        self.assertTrue(outside.exists())
        self.assertTrue((self.merged / "link.mp4").is_symlink())

    def test_merged_file_endpoints_require_the_creator_token(self):
        self.merged.mkdir(parents=True)
        (self.merged / "ok.mp4").write_bytes(b"x")
        status, _headers, _body = self.request("/api/merge/files/ok.mp4/download", token="wrong")
        self.assertEqual(status, 403)
        status, _data = self.json_request("/api/merge/files/ok.mp4/delete", data={}, token="wrong")
        self.assertEqual(status, 403)
        self.assertTrue((self.merged / "ok.mp4").exists())

    def test_merged_movies_listed_separately_from_projects(self):
        self.merged.mkdir(parents=True)
        (self.merged / "Oman-calosc.mp4").write_bytes(b"merged")
        with patch("photo_inventory.merge.require_ffmpeg_binaries", return_value=("ffmpeg", "ffprobe")), \
                patch("photo_inventory.merge.probe_video", side_effect=self.fake_probe()):
            status, data = self.json_request("/api/merge/sources")
        self.assertEqual(status, 200)
        self.assertEqual([item["file_name"] for item in data["merged"]], ["Oman-calosc.mp4"])
        self.assertEqual(data["merged"][0]["resolution"], "1080p")

    @staticmethod
    def header(headers, name):
        lowered = {key.casefold(): value for key, value in headers.items()}
        return lowered.get(name.casefold())

    def test_sources_are_sorted_newest_first_with_deterministic_ties(self):
        newest = 1_800_000_000
        cz1_final = self.projects / "oman-cz1" / "output_final.mp4"
        cz2_draft = self.projects / "oman-cz2" / "output_draft.mp4"
        cz2_final = self.projects / "oman-cz2" / "output_final.mp4"
        os.utime(cz1_final, (newest - 200, newest - 200))
        os.utime(cz2_draft, (newest - 200, newest - 200))  # same mtime as cz1 -> tie
        os.utime(cz2_final, (newest - 50, newest - 50))
        with patch("photo_inventory.merge.require_ffmpeg_binaries", side_effect=merge.MergeError("brak")):
            _status, first = self.json_request("/api/merge/sources")
            _status, second = self.json_request("/api/merge/sources")
        order = [(item["project_id"], item["variant"]) for item in first["sources"]]
        # Newest first; equal MP4 mtimes are ordered by the project's last activity (oman-cz2 was edited
        # later), then by project name, project_id and variant.
        self.assertEqual(order, [("oman-cz2", "final"), ("oman-cz2", "draft"), ("oman-cz1", "final")])
        self.assertEqual(order, [(item["project_id"], item["variant"]) for item in second["sources"]])
        mtimes = [item["mtime"] for item in first["sources"]]
        self.assertEqual(mtimes, sorted(mtimes, reverse=True))

    def test_merged_files_are_sorted_newest_first(self):
        self.merged.mkdir(parents=True)
        base = 1_800_000_000
        for name, when in [("a.mp4", base - 10), ("b.mp4", base), ("c.mp4", base - 10)]:
            path = self.merged / name
            path.write_bytes(b"merged")
            os.utime(path, (when, when))
        with patch("photo_inventory.merge.require_ffmpeg_binaries", side_effect=merge.MergeError("brak")):
            _status, data = self.json_request("/api/merge/sources")
        self.assertEqual([item["file_name"] for item in data["merged"]], ["b.mp4", "a.mp4", "c.mp4"])
        self.assertTrue(all(item["mtime"] for item in data["merged"]))

    def test_preview_serves_full_file_and_range_requests(self):
        content = bytes(range(256)) * 4  # 1024 bytes
        (self.projects / "oman-cz1" / "output_final.mp4").write_bytes(content)

        status, headers, body = self.request("/api/merge/preview/oman-cz1/final")
        self.assertEqual(status, 200)
        self.assertEqual(body, content)
        self.assertEqual(self.header(headers, "Content-Type"), "video/mp4")
        self.assertEqual(self.header(headers, "Accept-Ranges"), "bytes")

        status, headers, body = self.request("/api/merge/preview/oman-cz1/final", headers={"Range": "bytes=100-199"})
        self.assertEqual(status, 206)
        self.assertEqual(body, content[100:200])
        self.assertEqual(self.header(headers, "Content-Range"), "bytes 100-199/1024")
        self.assertEqual(self.header(headers, "Content-Length"), "100")

        status, headers, body = self.request("/api/merge/preview/oman-cz1/final", headers={"Range": "bytes=-10"})
        self.assertEqual(status, 206)
        self.assertEqual(body, content[-10:])

        status, headers, _body = self.request("/api/merge/preview/oman-cz1/final", headers={"Range": "bytes=5000-"})
        self.assertEqual(status, 416)
        self.assertEqual(self.header(headers, "Content-Range"), "bytes */1024")

    def test_preview_rejects_invalid_ids_variants_and_traversal(self):
        (self.projects / "oman-cz1" / "output_final.mp4").write_bytes(b"x" * 10)
        cases = {
            "nieznana jakość": "/api/merge/preview/oman-cz1/ultra",
            "wariant jako ścieżka": "/api/merge/preview/oman-cz1/..",
            "traversal w project_id": "/api/merge/preview/%2e%2e/final",
            "znak niedozwolony w project_id": "/api/merge/preview/C%3Aevil/final",
            "projekt bez MP4": "/api/merge/preview/bez-filmu/final",
            "nieistniejący projekt": "/api/merge/preview/nie-ma-takiego/final",
        }
        for label, path in cases.items():
            with self.subTest(label):
                status, _headers, _body = self.request(path)
                self.assertEqual(status, 400)
        status, _headers, _body = self.request("/api/merge/preview/oman-cz1%2F..%2Foman-cz1/final")
        self.assertIn(status, (400, 404))
        status, _headers, _body = self.request("/api/merge/preview/oman-cz1/final", token="wrong")
        self.assertEqual(status, 403)

    def test_preview_refuses_symlinked_rendered_file(self):
        outside = self.root / "outside.mp4"
        outside.write_bytes(b"secret")
        target = self.projects / "oman-cz2" / "output_draft.mp4"
        target.unlink()
        try:
            target.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"System nie pozwala tworzyć symlinków: {exc}")
        status, _headers, body = self.request("/api/merge/preview/oman-cz2/draft")
        self.assertEqual(status, 400)
        self.assertNotIn(b"secret", body)


class CreatorDuplicateHttpTests(unittest.TestCase):
    """Duplicating a project keeps its analysis and plan, drops render output, and stays safe."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.outside = self.root / "outside"
        self.outside.mkdir()
        self.app = CreatorApp(self.root)
        self.projects = self.app.project_root
        self.source = self.make_source_project("oman-cz1")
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

    def make_source_project(self, slug):
        folder = self.projects / slug
        (folder / "previews").mkdir(parents=True)
        source_root = str(self.root / "photos")
        (folder / "previews" / "000000000001.jpg").write_bytes(b"jpg-1")
        (folder / "manifest.json").write_text(json.dumps({
            "project_id": slug,
            "source_root": source_root,
            "photos": [{"photo_id": "000000000001", "relative_path": "day/0.jpg", "preview_path": "previews/000000000001.jpg"}],
            "summary": {"photo_count": 1},
        }), encoding="utf-8")
        (folder / "moments.json").write_text(json.dumps({"episodes": [], "vision_photo_ids": ["000000000001"]}), encoding="utf-8")
        (folder / "vision_notes.json").write_text(json.dumps({"photos": [{"photo_id": "000000000001", "vision_notes": "Góry."}]}), encoding="utf-8")
        (folder / "story_concepts.json").write_text(json.dumps({"concepts": [{"working_title": "Góry"}]}), encoding="utf-8")
        (folder / "storyboard.json").write_text(json.dumps({"title": "Góry", "scenes": [{"photo_id": "000000000001", "caption": "Szczyt", "duration_s": 4}]}), encoding="utf-8")
        (folder / "embeddings.npz").write_bytes(b"npz-bytes")
        (folder / "output_final.mp4").write_bytes(b"fake-final")
        (folder / "output_draft.mp4").write_bytes(b"fake-draft")
        (folder / ".creator_last_output").write_text("output_final.mp4", encoding="utf-8")
        (folder / "tts_cache").mkdir()
        (folder / "tts_cache" / "abc.wav").write_bytes(b"wav")
        self.app._save_state(folder, {
            "project_name": "Oman — część 1",
            "title": "Oman",
            "notes": "Byliśmy w górach.",
            "created_at": "2020-01-01T00:00:00+00:00",
            "source_dir": source_root,
        })
        return folder

    def request(self, path, *, data=None, token=None, method=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(self.base + path, data=body, method=method or ("POST" if data is not None else "GET"))
        if body is not None:
            request.add_header("Content-Type", "application/json")
        request.add_header("X-Creator-Token", self.token if token is None else token)
        try:
            with urlopen(request, timeout=4) as response:
                return response.status, json.loads(response.read() or b"{}")
        except HTTPError as exc:
            try:
                return exc.code, json.loads(exc.read() or b"{}")
            finally:
                exc.close()

    def duplicate(self, source_id, new_name, **kwargs):
        return self.request(f"/api/projects/{source_id}/duplicate", data={"new_name": new_name}, **kwargs)

    def test_duplicate_copies_analysis_and_skips_render_outputs(self):
        status, body = self.duplicate("oman-cz1", "Oman cz2")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["project_id"], "Oman-cz2")
        target = self.projects / "Oman-cz2"
        for name in ("manifest.json", "moments.json", "vision_notes.json", "story_concepts.json", "storyboard.json", "embeddings.npz", "creator_state.json"):
            self.assertTrue((target / name).is_file(), name)
        self.assertEqual((target / "previews" / "000000000001.jpg").read_bytes(), b"jpg-1")
        self.assertEqual(
            json.loads((target / "storyboard.json").read_text(encoding="utf-8")),
            json.loads((self.source / "storyboard.json").read_text(encoding="utf-8")),
        )
        self.assertFalse((target / "output_final.mp4").exists())
        self.assertFalse((target / "output_draft.mp4").exists())
        self.assertFalse((target / ".creator_last_output").exists())
        self.assertFalse((target / "tts_cache").exists())

    def test_duplicate_rewrites_project_id_and_keeps_source_root_and_source_intact(self):
        before = (self.source / "manifest.json").read_text(encoding="utf-8")
        status, _body = self.duplicate("oman-cz1", "Oman cz2")
        self.assertEqual(status, 200)
        target = self.projects / "Oman-cz2"
        copied = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(copied["project_id"], "Oman-cz2")
        self.assertEqual(copied["source_root"], str(self.root / "photos"))
        self.assertEqual((self.source / "manifest.json").read_text(encoding="utf-8"), before)
        state = self.app._state(target)
        self.assertEqual(state["project_name"], "Oman cz2")
        self.assertEqual(state["notes"], "Byliśmy w górach.")
        self.assertEqual(state["source_dir"], str(self.root / "photos"))
        self.assertNotEqual(state["created_at"], "2020-01-01T00:00:00+00:00")
        self.assertEqual(self.app._state(self.source)["project_name"], "Oman — część 1")
        self.assertEqual(self.app.list_projects()[0]["project_id"], "Oman-cz2")

    def test_duplicate_is_not_listed_as_merge_source(self):
        self.assertEqual(self.duplicate("oman-cz1", "Oman cz2")[0], 200)
        status, body = self.request("/api/merge/sources", method="GET")
        self.assertEqual(status, 200)
        listed = {item["project_id"] for item in body["sources"]}
        self.assertIn("oman-cz1", listed)
        self.assertNotIn("Oman-cz2", listed)
        self.assertEqual(body["merged"], [])

    def test_default_name_uses_source_id_with_kopia_suffix(self):
        status, body = self.request("/api/projects/oman-cz1/duplicate", data={})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["project_id"], "oman-cz1-kopia")

    def test_name_collision_with_existing_project_is_rejected(self):
        self.make_source_project("Oman-cz2")
        status, body = self.duplicate("oman-cz1", "Oman cz2")
        self.assertEqual(status, 409)
        self.assertEqual(body["error"], "Projekt o tej nazwie już istnieje. Wybierz inną nazwę.")
        status, body = self.duplicate("oman-cz1", "oman-cz1")
        self.assertEqual(status, 409)
        self.assertEqual(body["error"], "Projekt o tej nazwie już istnieje. Wybierz inną nazwę.")

    def test_busy_source_project_is_refused_with_409(self):
        with self.app._jobs_lock:
            self.app.active_project_jobs["oman-cz1"] = "job-1"
            self.app.jobs["job-1"] = {"kind": "render"}
        try:
            status, body = self.duplicate("oman-cz1", "Oman cz2")
        finally:
            with self.app._jobs_lock:
                self.app.active_project_jobs.pop("oman-cz1", None)
                self.app.jobs.pop("job-1", None)
        self.assertEqual(status, 409)
        self.assertIn("generowanie filmu", body["error"])
        self.assertFalse((self.projects / "Oman-cz2").exists())

    def test_missing_token_is_forbidden_and_creates_nothing(self):
        status, _body = self.duplicate("oman-cz1", "Oman cz2", token="")
        self.assertEqual(status, 403)
        self.assertFalse((self.projects / "Oman-cz2").exists())

    def test_path_traversal_in_source_or_target_is_rejected(self):
        status, _body = self.request("/api/projects/..%2F..%2Foutside/duplicate", data={"new_name": "x"})
        self.assertIn(status, (400, 404))
        status, _body = self.request("/api/projects/%2e%2e/duplicate", data={"new_name": "x"})
        self.assertEqual(status, 400)
        for bad_name in ("../../outside/evil", "..\\evil", "a/b", "..", "../evil"):
            status, body = self.duplicate("oman-cz1", bad_name)
            self.assertEqual(status, 400, bad_name)
        self.assertFalse((self.root / "evil").exists())
        self.assertFalse((self.projects / "evil").exists())
        self.assertEqual(list(self.outside.iterdir()), [])

    def test_symlinked_source_project_is_refused(self):
        link = self.projects / "linked"
        try:
            os.symlink(self.source, link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available on this platform")
        status, body = self.duplicate("linked", "Kopia linku")
        self.assertEqual(status, 400)
        self.assertIn("linkiem symbolicznym", body["error"])
        self.assertFalse((self.projects / "Kopia-linku").exists())

    def test_symlinked_files_inside_source_are_not_copied(self):
        outside_file = self.outside / "secret.npz"
        outside_file.write_bytes(b"do-not-copy")
        (self.source / "embeddings.npz").unlink()
        try:
            os.symlink(outside_file, self.source / "embeddings.npz")
        except (OSError, NotImplementedError):
            self.skipTest("symlinks are not available on this platform")
        status, _body = self.duplicate("oman-cz1", "Oman cz2")
        self.assertEqual(status, 200)
        target = self.projects / "Oman-cz2"
        self.assertFalse((target / "embeddings.npz").exists())
        self.assertFalse((target / "embeddings.npz").is_symlink())

    def test_failed_copy_removes_partial_target(self):
        def partial_then_fail(source, target, manifest, target_slug):
            (target / "storyboard.json").write_text("{}", encoding="utf-8")
            raise OSError("dysk pełny")

        with patch.object(self.app, "_copy_project_files", side_effect=partial_then_fail):
            status, body = self.duplicate("oman-cz1", "Oman cz2")
        self.assertEqual(status, 400)
        self.assertEqual(body["error"], "dysk pełny")
        self.assertFalse((self.projects / "Oman-cz2").exists())
        self.assertTrue((self.source / "storyboard.json").is_file())

    def test_duplicate_button_and_modal_are_in_the_home_page(self):
        request = Request(self.base + "/", headers={"X-Creator-Token": self.token})
        with urlopen(request, timeout=4) as response:
            page = response.read().decode("utf-8")
        self.assertIn("duplicateProjectModal", page)
        self.assertIn("Kopiuje skan zdjęć, analizę AI i ustawienia projektu — bez ponownego skanowania i bez wyrenderowanych plików MP4.", page)
        self.assertIn("Utwórz kopię", page)


if __name__ == "__main__":
    unittest.main()
