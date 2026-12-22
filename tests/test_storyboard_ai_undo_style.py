from __future__ import annotations

import io
import json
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

from photo_inventory.ai.pipeline import (
    EDIT_STYLE_OVERRIDE_RULE,
    NARRATION_STYLE_RULES,
    STORY_STYLE_DIRECTIVES,
    STORY_STYLES,
    VISUAL_REVIEW_SYSTEM_INSTRUCTION,
    AiError,
    _story_style_instruction,
    _validate_story_style,
)
from photo_inventory.project_scan import MANIFEST_SCHEMA
from photo_inventory.creator_web import (
    AI_HISTORY_FILE,
    AI_HISTORY_LIMIT,
    DEFAULT_STORY_STYLE,
    CreatorApp,
    _clean_state,
    create_server,
)

ROOT = Path(__file__).resolve().parents[1]
UI_HTML = (ROOT / "photo_inventory" / "creator_ui.html").read_text(encoding="utf-8")


class StoryboardUndoTests(unittest.TestCase):
    """Snapshots of the storyboard before successful AI feedback, plus undo."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "photos" / "day").mkdir(parents=True)
        Image.new("RGB", (60, 40), (80, 120, 160)).save(self.root / "photos" / "day" / "0.jpg")
        Image.new("RGB", (60, 40), (90, 130, 170)).save(self.root / "photos" / "day" / "1.jpg")
        self.app = CreatorApp(self.root)
        self.project_id = "undo-trip"
        self.project = self.app.project_root / self.project_id
        (self.project / "previews").mkdir(parents=True)
        self.ids = ["000000000001", "000000000002"]
        for index, photo_id in enumerate(self.ids):
            Image.new("RGB", (50, 30), (index * 40, 90, 120)).save(self.project / "previews" / f"{photo_id}.jpg")
        self.write_json("manifest.json", {
            "schema_version": MANIFEST_SCHEMA,
            "project_id": self.project_id,
            "source_root": str(self.root / "photos"),
            "photos": [
                {"photo_id": pid, "relative_path": f"day/{i}.jpg", "preview_path": f"previews/{pid}.jpg", "taken_at": None, "folder_tags": []}
                for i, pid in enumerate(self.ids)
            ],
        })
        self.write_json("moments.json", {"episodes": []})
        self.app._save_state(self.project, {"title": "Wyjazd", "notes": "Byliśmy w górach."})
        self.app.save_storyboard(self.project_id, {"title": "Wyjazd", "scenes": [
            {"photo_id": self.ids[0], "caption": "v0", "duration_s": 5},
        ]})
        self.server = create_server(self.app, "127.0.0.1", 0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.temp.cleanup()

    def write_json(self, name, value):
        (self.project / name).write_text(json.dumps(value), encoding="utf-8")

    def wait_job(self, job_id):
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            job = self.app.job(job_id)
            if job["status"] in {"done", "error"}:
                return job
            time.sleep(0.01)
        self.fail("Background task did not finish")

    def fake_storyboard_writing(self, caption):
        def fake(_project_id, **_kwargs):
            (self.project / "storyboard.json").write_text(json.dumps({
                "title": "Wyjazd",
                "scenes": [{"photo_id": self.ids[0], "caption": caption, "duration_s": 5}],
            }), encoding="utf-8")
            return {"scene_count": 1}
        return fake

    def run_feedback(self, caption, feedback="Popraw podpisy."):
        with (
            patch("photo_inventory.ai.pipeline.run_describe", return_value={"completed_count": 0, "skipped_count": 0}),
            patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=self.fake_storyboard_writing(caption)),
        ):
            job = self.wait_job(self.app.start_ai_job(self.project_id, "storyboard", {"feedback": feedback}))
        return job

    def current_caption(self):
        return json.loads((self.project / "storyboard.json").read_text(encoding="utf-8"))["scenes"][0]["caption"]

    def history(self):
        path = self.project / AI_HISTORY_FILE
        return json.loads(path.read_text(encoding="utf-8"))["snapshots"] if path.is_file() else []

    def undo_count(self):
        return self.app._state(self.project).get("ai_undo_count", 0)

    def test_successful_feedback_pushes_snapshot_of_previous_storyboard(self):
        job = self.run_feedback("v1", feedback="Dopisz fakt: nocowaliśmy w Sur.")
        self.assertEqual(job["status"], "done")
        self.assertEqual(self.current_caption(), "v1")
        snapshots = self.history()
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["storyboard"]["scenes"][0]["caption"], "v0")
        self.assertEqual(snapshots[0]["feedback_preview"], "Dopisz fakt: nocowaliśmy w Sur.")
        self.assertTrue(snapshots[0]["saved_at"])
        state = self.app._state(self.project)
        self.assertEqual(state["ai_undo_count"], 1)
        self.assertEqual(state["last_ai_feedback_preview"], "Dopisz fakt: nocowaliśmy w Sur.")
        self.assertTrue(state["last_ai_saved_at"])

    def test_snapshot_stack_keeps_only_last_five(self):
        for index in range(1, AI_HISTORY_LIMIT + 3):
            self.assertEqual(self.run_feedback(f"v{index}")["status"], "done")
        captions = [item["storyboard"]["scenes"][0]["caption"] for item in self.history()]
        self.assertEqual(len(captions), AI_HISTORY_LIMIT)
        self.assertEqual(captions, [f"v{i}" for i in range(2, AI_HISTORY_LIMIT + 2)])
        self.assertEqual(self.undo_count(), AI_HISTORY_LIMIT)

    def test_failed_ai_run_neither_writes_history_nor_changes_storyboard(self):
        def failing(_project_id, **_kwargs):
            raise AiError("symulowany błąd modelu")

        with (
            patch("photo_inventory.ai.pipeline.run_describe", return_value={"completed_count": 0, "skipped_count": 0}),
            patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=failing),
        ):
            job = self.wait_job(self.app.start_ai_job(self.project_id, "storyboard", {"feedback": "Zmień tekst."}))
        self.assertEqual(job["status"], "error")
        self.assertEqual(self.history(), [])
        self.assertEqual(self.undo_count(), 0)
        self.assertEqual(self.current_caption(), "v0")

    def test_generation_without_feedback_does_not_push_snapshot(self):
        with patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=self.fake_storyboard_writing("nowy")):
            job = self.wait_job(self.app.start_ai_job(self.project_id, "storyboard", {"force": True}))
        self.assertEqual(job["status"], "done")
        self.assertEqual(self.history(), [])
        self.assertEqual(self.undo_count(), 0)

    def test_undo_restores_previous_versions_in_order(self):
        self.run_feedback("v1")
        self.run_feedback("v2")
        result = self.app.undo_ai_storyboard(self.project_id)
        self.assertEqual(result["ai_undo_count"], 1)
        self.assertEqual(result["storyboard"]["scenes"][0]["caption"], "v1")
        self.assertEqual(self.current_caption(), "v1")
        self.assertEqual(self.undo_count(), 1)
        result = self.app.undo_ai_storyboard(self.project_id)
        self.assertEqual(result["ai_undo_count"], 0)
        self.assertEqual(self.current_caption(), "v0")
        self.assertEqual(self.undo_count(), 0)
        self.assertEqual(self.app._state(self.project).get("last_ai_feedback_preview", ""), "")
        with self.assertRaises(ValueError):
            self.app.undo_ai_storyboard(self.project_id)

    def test_manual_edit_after_ai_sets_flag_that_undo_clears(self):
        self.run_feedback("v1")
        self.assertFalse(self.app._state(self.project)["ai_manual_edit_since_ai"])
        self.app.edit_scene(self.project_id, {"action": "replace", "index": 0, "photo_id": self.ids[1]})
        self.assertTrue(self.app._state(self.project)["ai_manual_edit_since_ai"])
        self.app.undo_ai_storyboard(self.project_id)
        self.assertFalse(self.app._state(self.project)["ai_manual_edit_since_ai"])

    def test_undo_endpoint_over_http(self):
        self.run_feedback("v1")
        status, content_type, content = self.request(
            f"/api/projects/{self.project_id}/storyboard/undo-ai", data={},
        )
        self.assertEqual(status, 200)
        self.assertIn("json", content_type)
        payload = json.loads(content.decode("utf-8"))
        self.assertEqual(payload["ai_undo_count"], 0)
        self.assertEqual(payload["storyboard"]["scenes"][0]["caption"], "v0")
        status, _content_type, _content = self.request(
            f"/api/projects/{self.project_id}/storyboard/undo-ai", data={},
        )
        self.assertGreaterEqual(status, 400)

    def request(self, path, *, data=None):
        body = json.dumps(data).encode() if data is not None else None
        request = Request(self.base + path, data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        request.add_header("X-Creator-Token", self.server.creator_token)
        try:
            with urlopen(request, timeout=4) as response:
                return response.status, response.headers.get("Content-Type", ""), response.read()
        except HTTPError as exc:
            return exc.code, exc.headers.get("Content-Type", ""), exc.read()

    def test_legacy_files_without_new_fields_load_with_defaults(self):
        (self.project / "creator_state.json").write_text(json.dumps({
            "schema_version": 1,
            "state": {"title": "Stary projekt", "notes": ""},
        }), encoding="utf-8")
        state = self.app._state(self.project)
        self.assertEqual(state["story_style"], DEFAULT_STORY_STYLE)
        self.assertEqual(state["ai_undo_count"], 0)
        self.assertFalse(state["ai_manual_edit_since_ai"])
        self.assertNotIn("last_ai_feedback_preview", state)

    def test_corrupted_history_is_ignored_and_undo_reports_nothing_to_undo(self):
        (self.project / AI_HISTORY_FILE).write_text("{ to nie jest json", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.app.undo_ai_storyboard(self.project_id)
        self.assertEqual(self.current_caption(), "v0")

    def test_story_style_is_saved_and_validated_in_state(self):
        self.app.save_project_state(self.project_id, {"story_style": "documentary"})
        self.assertEqual(self.app._state(self.project)["story_style"], "documentary")
        with self.assertRaises(ValueError):
            self.app.save_project_state(self.project_id, {"story_style": "sarkastyczny"})
        for style in STORY_STYLES:
            self.assertEqual(_clean_state({"story_style": style})["story_style"], style)

    def test_story_style_reaches_storyboard_and_concepts_jobs(self):
        self.app.save_project_state(self.project_id, {"story_style": "adventurous"})
        seen = {}

        def fake_storyboard(_project_id, **kwargs):
            seen["storyboard"] = kwargs.get("story_style")
            return self.fake_storyboard_writing("v9")(_project_id, **kwargs)

        def fake_concepts(_project_id, **kwargs):
            seen["concepts"] = kwargs.get("story_style")
            (self.project / "story_concepts.json").write_text(json.dumps({"concepts": []}), encoding="utf-8")
            return {}

        with patch("photo_inventory.ai.pipeline.run_storyboard", side_effect=fake_storyboard):
            self.wait_job(self.app.start_ai_job(self.project_id, "storyboard", {"force": True}))
        with patch("photo_inventory.ai.pipeline.run_concepts", side_effect=fake_concepts):
            self.wait_job(self.app.start_ai_job(self.project_id, "concepts", {}))
        self.assertEqual(seen, {"storyboard": "adventurous", "concepts": "adventurous"})


class StoryStylePromptTests(unittest.TestCase):
    def test_every_style_has_a_directive_and_default_is_warm(self):
        self.assertEqual(set(STORY_STYLES), {"warm", "humorous", "adventurous", "documentary"})
        self.assertEqual(set(STORY_STYLE_DIRECTIVES), set(STORY_STYLES))
        self.assertEqual(DEFAULT_STORY_STYLE, "warm")
        self.assertEqual(_validate_story_style(None), "warm")
        self.assertEqual(_validate_story_style(""), "warm")

    def test_invalid_style_is_rejected(self):
        with self.assertRaises(AiError):
            _validate_story_style("ironiczny")
        with self.assertRaises(AiError):
            _story_style_instruction(["warm"])

    def test_style_is_marked_as_trusted_system_instruction(self):
        instruction = _story_style_instruction("documentary")
        self.assertIn("ZAUFANA INSTRUKCJA STYLU", instruction)
        self.assertIn(STORY_STYLE_DIRECTIVES["documentary"], instruction)
        self.assertIn("nigdy nie zmienia faktów", instruction)

    def test_visual_review_separates_compatibility_check_from_style_protection(self):
        self.assertIn("Twarda weryfikacja zgodności z kadrem", VISUAL_REVIEW_SYSTEM_INSTRUCTION)
        self.assertIn("Ochrona stylu narracji", VISUAL_REVIEW_SYSTEM_INSTRUCTION)
        self.assertIn("nie dotyczy parametru stylu", VISUAL_REVIEW_SYSTEM_INSTRUCTION)

    def test_edit_override_rule_is_still_separate_from_style(self):
        self.assertNotIn("ZAUFANA INSTRUKCJA STYLU", EDIT_STYLE_OVERRIDE_RULE)


class StyleToneCalibrationTests(unittest.TestCase):
    """First-pass tone: humour must be an active requirement, not a permission."""

    def test_humorous_directive_actively_requires_punchlines_and_warmth(self):
        directive = STORY_STYLE_DIRECTIVES["humorous"]
        self.assertIn("To wiodący ton", directive)
        self.assertIn("celną puentą", directive)
        self.assertIn("ciepłą autoironią", directive)
        self.assertIn("W większości scen", directive)
        self.assertIn("Unikaj dosłownego opisywania kadru", directive)
        self.assertNotIn("Dopuszczalny", directive)
        self.assertIn("Nie zmyślaj obiektów", directive)
        self.assertIn("nie kpij z ludzi", directive)

    def test_warm_and_adventurous_are_active_and_not_passive(self):
        warm = STORY_STYLE_DIRECTIVES["warm"]
        self.assertIn("CIEPŁY", warm)
        self.assertIn("wiodący ton", warm)
        self.assertIn("Nie pisz urzędowym sprawozdaniem", warm)
        self.assertNotIn("mów spokojnie", warm.casefold())
        adventurous = STORY_STYLE_DIRECTIVES["adventurous"]
        self.assertIn("PRZYGODOWY", adventurous)
        self.assertIn("mocna, krótka puenta", adventurous)
        self.assertIn("Nie opisuj kadru po kolei", adventurous)

    def test_documentary_stays_factual_and_contrasts_with_others(self):
        documentary = STORY_STYLE_DIRECTIVES["documentary"]
        self.assertIn("DOKUMENTALNY", documentary)
        self.assertIn("bez żartów", documentary)

    def test_narration_rules_separate_invented_facts_from_commentary(self):
        self.assertIn("Zakaz zmyślania dotyczy twardych faktów", NARRATION_STYLE_RULES)
        self.assertIn("nie wymyślaj obiektów, osób, miejsc, potraw ani wydarzeń", NARRATION_STYLE_RULES)
        self.assertIn("żartobliwa puenta", NARRATION_STYLE_RULES)
        self.assertIn("zakaz dosłownego opisywania kadru jest silny", NARRATION_STYLE_RULES)
        self.assertNotIn("neutralny, prawdziwy podpis", NARRATION_STYLE_RULES)

    def test_visual_review_forbids_flattening_humour_to_literal_description(self):
        instruction = VISUAL_REVIEW_SYSTEM_INSTRUCTION
        self.assertIn("Zakaz domysłów dotyczy wyłącznie faktów i widocznej zawartości kadru", instruction)
        self.assertIn("nie dopisuj obiektów, zwierząt, osób, miejsc ani wydarzeń", instruction)
        self.assertIn("NIE spłaszczaj żartobliwych puent", instruction)
        self.assertIn("do dosłownego, suchego opisu kadru", instruction)
        self.assertIn("korekta dotyczy faktu, nie tonu", instruction)


class CreatorUiContractTests(unittest.TestCase):
    def test_step_one_has_story_style_selector_with_help(self):
        self.assertIn('<label for="storyStyle">Styl narracji</label', UI_HTML)
        for value in STORY_STYLES:
            self.assertIn(f'<option value="{value}"', UI_HTML)
        selector_block = UI_HTML[UI_HTML.index('id="storyStyle"'):UI_HTML.index('id="focusWrap"')]
        self.assertIn('class="help"', selector_block)

    def test_notes_help_points_to_facts_and_style(self):
        self.assertIn("kotwice do zdjęć", UI_HTML)
        self.assertIn("„Styl narracji”", UI_HTML)

    def test_undo_controls_and_confirm_exist(self):
        self.assertIn('id="aiUndoBar"', UI_HTML)
        self.assertIn("↩ Cofnij ostatnią poprawkę AI", UI_HTML)
        self.assertIn("Zatwierdź (ukryj)", UI_HTML)
        self.assertIn('id="aiUndoCount"', UI_HTML)
        self.assertIn("↩ Cofnij poprawkę AI (${count})", UI_HTML)
        self.assertIn("/storyboard/undo-ai", UI_HTML)
        self.assertIn("ai_manual_edit_since_ai", UI_HTML)
        self.assertIn("confirm(", UI_HTML)


if __name__ == "__main__":
    unittest.main()
