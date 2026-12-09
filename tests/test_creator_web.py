from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from photo_inventory.creator_web import CreatorApp, create_server


class CreatorWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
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

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def write_json(self, name, value):
        (self.project / name).write_text(json.dumps(value), encoding="utf-8")

    def request(self, path, *, data=None, token=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(self.base + path, data=body, method="POST" if data is not None else "GET")
        if body is not None:
            request.add_header("Content-Type", "application/json")
        request.add_header("X-Creator-Token", token or self.token)
        try:
            with urlopen(request, timeout=4) as response:
                content_type = response.headers.get("Content-Type", "")
                content = response.read()
                return response.status, content_type, content
        except HTTPError as exc:
            return exc.code, exc.headers.get("Content-Type", ""), exc.read()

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
        self.app.save_project_state(self.project_id, {"answers": "W Gdańsku", "selected_concept": 2})
        result = self.app.project(self.project_id)
        self.assertEqual(result["stage"], "concepts")
        self.assertEqual(result["concepts"]["concepts"][1]["id"], 2)
        self.assertEqual(result["state"]["answers"], "W Gdańsku")
        self.assertEqual(result["state"]["selected_concept"], 2)

    def test_story_edits_alternatives_duration_preview_and_traversal(self):
        status, content_type, image = self.request(f"/api/project/{self.project_id}/thumb/{self.ids[0]}")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "image/jpeg")
        status, _type, body = self.request(f"/api/project/{self.project_id}/alternatives/{self.ids[0]}")
        self.assertEqual(json.loads(body)["photos"][0]["photo_id"], self.ids[1])
        status, _type, body = self.request(f"/api/project/{self.project_id}/scene", data={"action": "update", "index": 0, "duration_s": 7, "caption": "Nad morzem"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["total_duration_s"], 7)
        self.assertEqual(self.app.project(self.project_id)["storyboard"]["scenes"][0]["caption"], "Nad morzem")
        status, preview_type, preview = self.request(f"/api/project/{self.project_id}/storyboard-preview")
        self.assertEqual(status, 200)
        self.assertIn("text/html", preview_type)
        self.assertIn("Nad morzem".encode(), preview)
        status, _type, _body = self.request(f"/api/project/{self.project_id}/thumb/../../../../etc/passwd")
        self.assertIn(status, {400, 404})
        with self.assertRaises(ValueError):
            self.app._project_dir("../outside")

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
        self.assertTrue((self.app.project_root / project_id / "user_notes.txt").is_file())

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


if __name__ == "__main__":
    unittest.main()
