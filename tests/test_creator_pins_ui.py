"""Offline tests for pinning photos into the AI pool from the web UI (PR #65).

No network and no threads beyond the local HTTP server; Gemini and run_describe are patched.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from photo_inventory.ai import pipeline
from photo_inventory.ai.pipeline import MANIFEST_SCHEMA, MAX_PINNED_VISION_PHOTOS
from photo_inventory.creator_web import CREATOR_STATE_SCHEMA, CreatorApp, create_server

UI_PATH = Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html"
SLUG = "pins-test"
P1 = "0000000000a1"
P2 = "0000000000a2"
P3 = "0000000000a3"
V1 = "0000000000b1"


def photo(photo_id: str, media_type: str = "photo") -> dict:
    return {
        "photo_id": photo_id,
        "relative_path": f"{photo_id}.{'mp4' if media_type == 'video' else 'jpg'}",
        "media_type": media_type,
        "taken_at": "2025-01-01T10:00:00",
        "folder_tags": [],
        "place_label": None,
        "duration_s": 12.0 if media_type == "video" else None,
        "width": 100,
        "height": 80,
        "has_audio": False,
    }


class PinsHttpTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.app = CreatorApp(self.root)
        self.folder = self.app.project_root / SLUG
        self.folder.mkdir(parents=True)
        self.photos = [photo(P1), photo(P2), photo(P3), photo(V1, "video")]
        (self.folder / "manifest.json").write_text(
            json.dumps({"schema_version": MANIFEST_SCHEMA, "project_id": SLUG, "photos": self.photos}), encoding="utf-8"
        )
        (self.folder / "storyboard.json").write_text(json.dumps({"title": "Test", "scenes": []}), encoding="utf-8")
        (self.folder / "moments.json").write_text(
            json.dumps({
                "schema_version": pipeline.MOMENTS_SCHEMA,
                "episodes": [{"episode_id": "e1", "photo_ids": [P1, P2, P3, V1], "bursts": []}],
                "vision_photo_ids": [P1],
                "pinned_photo_ids": [],
            }),
            encoding="utf-8",
        )
        (self.folder / "vision_notes.json").write_text(
            json.dumps({"photos": [{"photo_id": P1, "vision_notes": "Ratusz w słońcu."}]}), encoding="utf-8"
        )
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

    def request(self, path, *, data=None, method=None):
        body = json.dumps(data).encode() if data is not None else None
        req = Request(self.base + path, data=body, method=method or ("POST" if data is not None else "GET"))
        if body is not None:
            req.add_header("Content-Type", "application/json")
        req.add_header("X-Creator-Token", self.token)
        try:
            with urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read().decode("utf-8") or "{}")
        except HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8") or "{}")

    def project(self):
        status, doc = self.request(f"/api/project/{SLUG}")
        self.assertEqual(status, 200)
        return doc

    def pins(self, photo_id, pinned):
        return self.request(f"/api/project/{SLUG}/pins", data={"photo_id": photo_id, "pinned": pinned})

    def moments(self):
        return json.loads((self.folder / "moments.json").read_text(encoding="utf-8"))

    # GET project fields -------------------------------------------------------------
    def test_project_exposes_pin_fields(self):
        doc = self.project()
        self.assertEqual(doc["pinned_max"], MAX_PINNED_VISION_PHOTOS)
        self.assertEqual(doc["pinned_photo_ids"], [])
        self.assertEqual(doc["vision_photo_ids"], [P1])
        self.assertEqual(doc["pending_pinned_ids"], [])

    def test_pending_excludes_clips_when_videos_disabled(self):
        # A video in the manifest turns ai_include_videos on by default; switch it off explicitly.
        (self.folder / "creator_state.json").write_text(
            json.dumps({"schema_version": CREATOR_STATE_SCHEMA, "state": {"ai_include_videos": False}}), encoding="utf-8"
        )
        self.pins(P2, True)
        self.pins(V1, True)
        doc = self.project()
        self.assertEqual(doc["pinned_photo_ids"], [P2, V1])
        self.assertEqual(doc["pending_pinned_ids"], [P2])

    # POST /pins ---------------------------------------------------------------------
    def test_pin_photo_and_clip_then_idempotent(self):
        status, doc = self.pins(P2, True)
        self.assertEqual(status, 200)
        self.assertEqual(doc["pinned_photo_ids"], [P2])
        status, doc = self.pins(V1, True)
        self.assertEqual(doc["pinned_photo_ids"], [P2, V1])
        status, doc = self.pins(P2, True)
        self.assertEqual(status, 200)
        self.assertEqual(doc["pinned_photo_ids"], [P2, V1])
        status, doc = self.pins(V1, False)
        self.assertEqual(doc["pinned_photo_ids"], [P2])
        self.assertEqual(self.moments()["pinned_photo_ids"], [P2])

    def test_pin_never_touches_vision_pool(self):
        self.pins(P3, True)
        self.assertEqual(self.moments()["vision_photo_ids"], [P1])

    def test_bad_shape_is_400(self):
        self.assertEqual(self.request(f"/api/project/{SLUG}/pins", data={"photo_id": P1, "pinned": "yes"})[0], 400)
        self.assertEqual(self.request(f"/api/project/{SLUG}/pins", data={"photo_id": 7, "pinned": True})[0], 400)
        self.assertEqual(self.request(f"/api/project/{SLUG}/pins", data={"pinned": True})[0], 400)

    def test_unknown_photo_is_400(self):
        status, doc = self.pins("nieistnieje", True)
        self.assertEqual(status, 400)
        self.assertIn("error", doc)

    def test_busy_project_is_409(self):
        with patch.object(self.app, "_assert_project_idle", side_effect=__import__(
            "photo_inventory.creator_web", fromlist=["ProjectBusyError"]).ProjectBusyError("zajęty")):
            status, _ = self.pins(P2, True)
        self.assertEqual(status, 409)
        self.assertEqual(self.moments()["pinned_photo_ids"], [])

    def test_limit_is_enforced_by_backend(self):
        many = [photo(f"{0x100 + i:012x}") for i in range(MAX_PINNED_VISION_PHOTOS + 1)]
        self.photos = many
        (self.folder / "moments.json").write_text(
            json.dumps({"schema_version": pipeline.MOMENTS_SCHEMA, "episodes": [], "vision_photo_ids": [], "pinned_photo_ids": []}),
            encoding="utf-8",
        )
        (self.folder / "manifest.json").write_text(json.dumps({"schema_version": MANIFEST_SCHEMA, "project_id": SLUG, "photos": many}), encoding="utf-8")
        for item in many[:MAX_PINNED_VISION_PHOTOS]:
            self.assertEqual(self.pins(item["photo_id"], True)[0], 200)
        status, doc = self.pins(many[-1]["photo_id"], True)
        self.assertEqual(status, 400)
        self.assertIn("error", doc)
        self.assertEqual(self.pins(many[0]["photo_id"], False)[0], 200)

    # describe pinned_only ------------------------------------------------------------
    def test_describe_pinned_only_passes_missing_pins(self):
        self.pins(P2, True)
        with patch.object(CreatorApp, "start_pinned_describe", return_value={"job_id": "job-1"}) as start:
            status, doc = self.request(f"/api/project/{SLUG}/describe", data={"pinned_only": True})
        self.assertEqual(status, 200)
        self.assertEqual(doc, {"job_id": "job-1"})
        start.assert_called_once_with(SLUG)

    def test_start_pinned_describe_uses_missing_ids_only(self):
        (self.folder / "creator_state.json").write_text(
            json.dumps({"schema_version": CREATOR_STATE_SCHEMA, "state": {"ai_include_videos": False}}), encoding="utf-8"
        )
        self.pins(P2, True)
        self.pins(V1, True)
        with patch.object(pipeline, "run_describe", return_value={"completed_count": 1}) as run, \
                patch.object(self.app, "_start_job", return_value="job-9") as start_job:
            result = self.app.start_pinned_describe(SLUG)
            self.assertEqual(result, {"job_id": "job-9"})
            self.assertEqual(start_job.call_args.kwargs["job_type"], "describe")
            self.assertIn("przypięte", start_job.call_args.args[0].lower())
            do_job = start_job.call_args.args[1]
            do_job(lambda *_a, **_k: None)
        kwargs = run.call_args.kwargs
        self.assertEqual(kwargs["photo_ids"], [P2])
        self.assertIs(kwargs["include_videos"], False)
        self.assertTrue(kwargs["execute"])

    def test_describe_pinned_only_empty_returns_200_without_job(self):
        self.pins(P1, True)  # already in vision pool with a note
        with patch.object(self.app, "_start_job") as start_job, \
                patch.object(pipeline, "run_describe") as run:
            status, doc = self.request(f"/api/project/{SLUG}/describe", data={"pinned_only": True})
        self.assertEqual(status, 200)
        self.assertIsNone(doc["job_id"])
        self.assertEqual(doc["message"], "Wszystkie przypięte kadry są już w puli analizy AI.")
        start_job.assert_not_called()
        run.assert_not_called()

    def test_describe_without_pinned_only_is_unchanged(self):
        with patch.object(self.app, "start_ai_job", return_value="job-plain") as start_ai, \
                patch.object(self.app, "start_pinned_describe") as pinned:
            status, doc = self.request(f"/api/project/{SLUG}/describe", data={})
        self.assertEqual(status, 200)
        self.assertEqual(doc, {"job_id": "job-plain"})
        start_ai.assert_called_once()
        pinned.assert_not_called()

    def test_describe_pinned_only_false_is_unchanged(self):
        with patch.object(self.app, "start_ai_job", return_value="job-plain") as start_ai, \
                patch.object(self.app, "start_pinned_describe") as pinned:
            status, _ = self.request(f"/api/project/{SLUG}/describe", data={"pinned_only": False})
        self.assertEqual(status, 200)
        start_ai.assert_called_once()
        pinned.assert_not_called()


class PinsUiStructureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = UI_PATH.read_text(encoding="utf-8")
        cls.script = cls.page.split("<script>", 1)[1].split("</script>", 1)[0]

    def test_browser_and_toggle_exist(self):
        self.assertIn('id="pinBrowser"', self.page)
        self.assertIn('id="pinBrowserToggle"', self.page)
        self.assertIn('id="pinGrid"', self.page)
        self.assertIn("Przypnij zdjęcia do puli AI", self.page)

    def test_pin_browser_is_in_step2_before_editor(self):
        # Step 2 holds the browser; the editor (#editor) is a separate block that must not contain it.
        self.assertLess(self.page.index('id="step2"'), self.page.index('id="pinBrowser"'))
        self.assertLess(self.page.index('id="pinBrowser"'), self.page.index('id="editor"'))

    def test_calls_pins_and_pinned_only_endpoints(self):
        self.assertIn("/pins", self.script)
        self.assertIn("pinned_only: true", self.script)

    def test_pinned_only_is_not_sent_from_plain_describe(self):
        self.assertEqual(self.script.count("pinned_only"), 1)

    def test_grid_is_lazy_and_text_safe(self):
        self.assertIn('image.loading = "lazy"', self.page)
        self.assertIn("textContent", self.page)

    def test_no_magic_limit_literal(self):
        self.assertNotIn("(0/40)", self.page)
        self.assertNotRegex(self.script, r"\b40\b")

    def test_honest_copy_present(self):
        self.assertIn("Samo przypięcie nie uruchamia Gemini", self.page)
        self.assertIn("nie gwarantuje sceny", self.page)

    def test_script_is_valid_javascript(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available")
        scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", self.page, re.S)
        self.assertTrue(scripts)
        for index, source in enumerate(scripts):
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as handle:
                handle.write(source)
                path = handle.name
            try:
                result = subprocess.run([node, "--check", path], capture_output=True, text=True, timeout=30)
            finally:
                Path(path).unlink(missing_ok=True)
            self.assertEqual(result.returncode, 0, f"inline script {index}: {result.stderr}")



def js_function(script: str, name: str) -> str:
    start = script.index(f"function {name}(")
    return script[start:script.index("\n      }\n", start)]


def js_handler(script: str, marker: str) -> str:
    start = script.index(marker)
    return script[start:script.index("\n      };\n", start)]


class PinsUiManualTestFixesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.page = UI_PATH.read_text(encoding="utf-8")
        cls.script = cls.page.split("<script>", 1)[1].split("</script>", 1)[0]

    # 1. Clearing the previous project on a new scan and on return to the list.
    def test_reset_project_view_clears_previous_project(self):
        body = js_function(self.script, "resetProjectView")
        for fragment in [
            "resetTransientProjectUi();",
            "project = null;",
            "allPhotos = [];",
            '$("scanSummary").textContent = "";',
            '"editor"',
            '$("storyboardTitle").value = "";',
            '$("pinBrowser").classList.add("hidden");',
            '$("pinSearch").value = "";',
            '$("pinGrid").replaceChildren();',
            '$("scenes").replaceChildren();',
        ]:
            self.assertIn(fragment, body)
        self.assertNotIn("closePhotoLightbox", body, "must not flush location edits of the old project")

    def test_new_project_resets_view_before_scan_starts(self):
        handler = js_handler(self.script, '$("createBtn").onclick = async () => {')
        self.assertIn("resetProjectView();", handler)
        self.assertLess(handler.index("resetProjectView();"), handler.index('api("/api/projects"'))

    def test_home_button_uses_the_same_reset(self):
        handler = js_handler(self.script, '$("homeBtn").onclick = async () => {')
        self.assertIn("resetProjectView();", handler)
        self.assertNotIn("allPhotos = [];", handler)

    # 2. Readiness: no analysis, no pin panel and no misleading 0/— for an unloaded project.
    def test_ready_predicate_requires_loaded_summary(self):
        self.assertIn("Number.isInteger(project.pinned_max)", js_function(self.script, "projectIsReady"))

    def test_prepare_and_resume_locked_until_ready(self):
        sync = js_function(self.script, "syncActions")
        self.assertIn('["prepareBtn", "resumeAnalysisBtn", "regenConcepts"].forEach(', sync)
        self.assertIn("(id) => ($(id).disabled = busy || !projectIsReady())", sync)
        self.assertIn('["sourcePath", "pickSource"].includes(el.id) && projectIsReady()', sync)

    def test_pin_toggle_label_and_state_follow_readiness(self):
        body = js_function(self.script, "renderPinControls")
        self.assertIn("toggle.disabled = !ready || locked;", body)
        self.assertIn('ready ? `Przypnij zdjęcia do puli AI (${pinned.length}/${limitText})` : "Przypnij zdjęcia do puli AI";', body)
        self.assertIn('$("pinBrowser").classList.add("hidden");', body)

    def test_pin_controls_render_after_busy_lock_pass(self):
        sync = js_function(self.script, "syncActions")
        self.assertNotIn("renderPinControls();", sync[: sync.index("const hasConcepts")])
        self.assertGreater(sync.index("renderPinControls();"), sync.index('$("busyNotice").classList.toggle'))

    def test_pin_handlers_refuse_unloaded_project(self):
        self.assertIn("if (!projectIsReady() || pinControlsLocked()) return;", js_function(self.script, "togglePin"))
        self.assertIn("if (!projectIsReady()) return;", js_handler(self.script, '$("pinBrowserToggle").onclick = () => {'))

    # 3. Failed first scan: readable error, Step 1 reachable, nothing unlocked for a missing project.
    def test_failed_first_scan_returns_to_step_one(self):
        handler = js_handler(self.script, '$("createBtn").onclick = async () => {')
        error_branch = handler[handler.index('if (j.status === "error")'):]
        for fragment in ["project.busy = false;", "setStep(1);", "syncActions();", "Popraw folder"]:
            self.assertIn(fragment, error_branch)
        self.assertIn('$("workspace").insertBefore($("newForm"), $("step2"));', handler)

    def test_open_project_failure_for_temp_project_unlocks_and_returns(self):
        body = js_function(self.script, "openProject")
        self.assertIn("if (project && !projectIsReady()) {", body)
        self.assertIn("setStep(1);", body)

    # Search field: styled like .field inputs and wide enough for the placeholder.
    def test_pin_search_style_is_wide_and_matches_fields(self):
        style = self.page.split("<style>", 1)[1].split("</style>", 1)[0]
        start = style.index("#pinSearch {")
        rule = style[start:style.index("}", start)]
        for fragment in ["font: inherit", "border: 1px solid #b9c6d2", "border-radius: 9px", "padding: 10px", "min-width: 220px", "max-width: 360px", "flex: 1 1 240px"]:
            self.assertIn(fragment, rule)

    def test_no_misleading_count_before_load(self):
        self.assertNotIn("(0/—)", self.page)
        self.assertIn('id="pinBrowserToggle"', self.page)


if __name__ == "__main__":
    unittest.main()
