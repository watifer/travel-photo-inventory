"""Step 2 polish: scan-warning dismissal, AI option visibility in the storyboard editor, photo-only selection count.

Offline only. The node checks run the real extracted functions against a tiny fake DOM and fake localStorage.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

UI_PATH = Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html"


def _ui() -> str:
    return UI_PATH.read_text(encoding="utf-8")


def _scripts() -> str:
    return "\n".join(re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", _ui(), re.S))


def _function_source(script: str, name: str) -> str:
    match = re.search(rf"function {name}\(", script)
    if not match:
        raise AssertionError(f"function {name} is not defined")
    depth = 0
    started = False
    for index in range(match.start(), len(script)):
        char = script[index]
        if char == "{":
            depth += 1
            started = True
        elif char == "}":
            depth -= 1
            if started and depth == 0:
                return script[match.start(): index + 1]
    raise AssertionError(f"unterminated body for {name}")


def _block(start_marker: str, end_marker: str) -> str:
    text = _scripts()
    start = text.index(start_marker)
    end = text.index(end_marker, start) + len(end_marker)
    return text[start:end]


class ScanWarningsBarStaticTests(unittest.TestCase):
    def test_close_button_is_created_with_dom_api_and_labelled(self):
        script = _scripts()
        self.assertIn('document.createElement("button")', script)
        self.assertIn('scanWarningsClose.type = "button";', script)
        self.assertIn('scanWarningsClose.textContent = "×";', script)
        self.assertIn('scanWarningsClose.setAttribute("aria-label", "Ukryj ostrzeżenia skanu");', script)
        self.assertIn('$("scanWarnings").append(scanWarningsClose);', script)

    def test_scan_warning_code_never_uses_innerhtml(self):
        script = _scripts()
        block = _block("      const scanWarningsMemory", '      $("scanWarnings").append(scanWarningsClose);\n')
        block += "".join(_function_source(script, name) for name in ("renderScanWarnings", "renderSelectionInfo"))
        self.assertNotIn("innerHTML", block)

    def test_close_persists_per_project_and_signature_with_fallback(self):
        script = _scripts()
        self.assertIn('return "travelPhoto.scanWarningsClosed." + projectId;', script)
        self.assertIn("return JSON.stringify(warnings);", script)
        self.assertIn("window.localStorage.setItem(key, signature);", script)
        self.assertIn("window.localStorage.getItem(key);", script)
        self.assertGreaterEqual(script.count("} catch (_) {"), 2)

    def test_warning_styles_are_scoped_to_the_scan_bar(self):
        css = _ui()
        self.assertIn("#scanWarnings {", css)
        self.assertIn("#scanWarningsClose {", css)


class AiOptionVisibilityStaticTests(unittest.TestCase):
    def test_auto_place_facts_checkbox_uses_the_same_class_as_include_videos(self):
        html = _ui()
        video = re.search(r'<input id="aiIncludeVideos" class="([^"]+)"', html)
        facts = re.search(r'<input id="autoPlaceFacts" class="([^"]+)"', html)
        self.assertIsNotNone(video)
        self.assertIsNotNone(facts)
        self.assertEqual(video.group(1), facts.group(1))

    def test_all_video_option_toggles_go_through_the_shared_helper(self):
        script = _scripts()
        self.assertNotIn('$("aiVideoOptionField").classList.toggle("hidden", videos === 0);', script)
        self.assertNotIn('$("aiVideoOptionField").classList.toggle("hidden", !allPhotos', script)
        self.assertIn("refreshAiVideoOption();", script)

    def test_step2_view_switch_refreshes_both_option_fields(self):
        body = _function_source(_scripts(), "setStep2Mode")
        self.assertIn("refreshAiOptionFields();", body)

    def test_refresh_helpers_never_touch_checkbox_values(self):
        script = _scripts()
        for name in ("refreshAiVideoOption", "refreshAutoPlaceFactsOption", "refreshAiOptionFields"):
            body = _function_source(script, name)
            self.assertIsNone(re.search(r"\.checked\s*=(?!=)", body), name)


class SelectionInfoStaticTests(unittest.TestCase):
    def test_selection_info_counts_photos_only(self):
        body = _function_source(_scripts(), "renderSelectionInfo")
        self.assertIn("const imageCount = Math.max(0, (project.photo_count || 0) - (project.video_count || 0));", body)
        self.assertIn("if (imageCount > 150)", body)
        self.assertIn("Math.max(0, imageCount - project.selected_count)", body)
        self.assertNotIn("project.photo_count > 150", _scripts())

    def test_sync_media_ui_refreshes_selection_info(self):
        self.assertIn("renderSelectionInfo();", _function_source(_scripts(), "syncProjectMediaUi"))


_NODE_PRELUDE = r"""
const els = {};
function makeEl(id) {
  const classes = new Set();
  return {
    id,
    value: "",
    append() {},
    replaceChildren() {},
    checked: false,
    textContent: "",
    classList: {
      add(c) { classes.add(c); },
      remove(c) { classes.delete(c); },
      contains(c) { return classes.has(c); },
      toggle(c, force) {
        const on = force === undefined ? !classes.has(c) : !!force;
        if (on) classes.add(c); else classes.delete(c);
        return on;
      },
    },
  };
}
const $ = (id) => (els[id] ??= makeEl(id));
const document = { createElement: () => ({ textContent: "" }) };
let step2Mode = "concepts";
let project = null;
let allPhotos = [];
let locationItems = new Map();
const storage = new Map();
let storageBroken = false;
const window = {
  localStorage: {
    getItem(k) { if (storageBroken) throw new Error("blocked"); return storage.has(k) ? storage.get(k) : null; },
    setItem(k, v) { if (storageBroken) throw new Error("blocked"); storage.set(k, String(v)); },
  },
};
$("storyStyle").value = "documentary";
$("useGpsLocations").checked = true;
"""


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class NodeBehaviourTests(unittest.TestCase):
    FUNCTIONS = (
        "isStoryboardEditingView",
        "refreshAiVideoOption",
        "refreshAutoPlaceFactsOption",
        "refreshAiOptionFields",
        "scanWarningsStorageKey",
        "scanWarningsSignature",
        "readScanWarningsClosed",
        "rememberScanWarningsClosed",
        "currentScanWarnings",
        "renderScanWarnings",
        "renderSelectionInfo",
    )

    def _run(self, scenario: str) -> dict:
        script = _scripts()
        parts = [_NODE_PRELUDE, "const scanWarningsMemory = new Map();"]
        parts += [_function_source(script, name) for name in self.FUNCTIONS]
        parts.append(scenario)
        source = "\n".join(parts)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenario.js"
            path.write_text(source, encoding="utf-8")
            result = subprocess.run(["node", str(path)], capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_editor_view_hides_both_options_and_keeps_checkbox_values(self):
        out = self._run("""
          project = { project_id: "p1", storyboard: { scenes: [] } };
          allPhotos = [{ media_type: "video" }, { media_type: "photo" }];
          locationItems = new Map([["a.jpg", {}]]);
          $("aiIncludeVideos").checked = true;
          $("autoPlaceFacts").checked = false;
          step2Mode = "editor";
          refreshAiOptionFields();
          const editor = {
            video: $("aiVideoOptionField").classList.contains("hidden"),
            facts: $("autoPlaceFactsField").classList.contains("hidden"),
            videoChecked: $("aiIncludeVideos").checked,
            factsChecked: $("autoPlaceFacts").checked,
          };
          console.log(JSON.stringify({ editor }));
        """)
        self.assertEqual(out["editor"], {"video": True, "facts": True, "videoChecked": True, "factsChecked": False})

    def test_concept_view_restores_each_option_by_its_own_rule(self):
        out = self._run("""
          project = { project_id: "p1", storyboard: { scenes: [] } };
          allPhotos = [{ media_type: "video" }, { media_type: "photo" }];
          locationItems = new Map([["a.jpg", {}]]);
          step2Mode = "editor";
          refreshAiOptionFields();
          step2Mode = "concepts";
          refreshAiOptionFields();
          const concepts = {
            video: $("aiVideoOptionField").classList.contains("hidden"),
            facts: $("autoPlaceFactsField").classList.contains("hidden"),
          };
          // Without videos, or outside the documentary style / GPS, the rules still hide the fields.
          allPhotos = [{ media_type: "photo" }];
          refreshAiOptionFields();
          const noVideos = $("aiVideoOptionField").classList.contains("hidden");
          $("storyStyle").value = "warm";
          refreshAiOptionFields();
          const notDocumentary = $("autoPlaceFactsField").classList.contains("hidden");
          console.log(JSON.stringify({ concepts, noVideos, notDocumentary }));
        """)
        self.assertEqual(out["concepts"], {"video": False, "facts": False})
        self.assertTrue(out["noVideos"])
        self.assertTrue(out["notDocumentary"])

    def test_selection_info_counts_only_photos(self):
        out = self._run("""
          project = { photo_count: 180, video_count: 20, selected_count: 30 };
          renderSelectionInfo();
          const big = { text: $("selectionInfo").textContent, shown: !$("selectionInfo").classList.contains("hidden") };
          project = { photo_count: 155, video_count: 10, selected_count: 30 };
          renderSelectionInfo();
          const videosOnly = { shown: !$("selectionInfo").classList.contains("hidden") };
          console.log(JSON.stringify({ big, videosOnly }));
        """)
        self.assertTrue(out["big"]["shown"])
        self.assertIn("Znaleziono 160 zdjęć", out["big"]["text"])
        self.assertIn("pozostałe 130 ujęć", out["big"]["text"])
        self.assertFalse(out["videosOnly"]["shown"], "145 photos must not trigger the 150-photo notice")

    def test_scan_warning_bar_stays_closed_for_same_project_and_signature(self):
        out = self._run("""
          project = { project_id: "p1", scan_warnings: ["Pominięto 1 identyczną kopię"] };
          renderScanWarnings();
          const before = !$("scanWarnings").classList.contains("hidden");
          rememberScanWarningsClosed(scanWarningsStorageKey("p1"), scanWarningsSignature(currentScanWarnings()));
          renderScanWarnings();                       // same as a page reload: memory is not the source here
          const afterClose = $("scanWarnings").classList.contains("hidden");
          const keys = [...storage.keys()];
          console.log(JSON.stringify({ before, afterClose, keys }));
        """)
        self.assertTrue(out["before"])
        self.assertTrue(out["afterClose"])
        self.assertEqual(out["keys"], ["travelPhoto.scanWarningsClosed.p1"])

    def test_changed_warnings_or_other_project_show_the_bar_again(self):
        out = self._run("""
          project = { project_id: "p1", scan_warnings: ["a"] };
          rememberScanWarningsClosed(scanWarningsStorageKey("p1"), scanWarningsSignature(["a"]));
          renderScanWarnings();
          const same = $("scanWarnings").classList.contains("hidden");
          project = { project_id: "p1", scan_warnings: ["a", "b"] };
          renderScanWarnings();
          const changed = !$("scanWarnings").classList.contains("hidden");
          project = { project_id: "p2", scan_warnings: ["a"] };
          renderScanWarnings();
          const otherProject = !$("scanWarnings").classList.contains("hidden");
          console.log(JSON.stringify({ same, changed, otherProject }));
        """)
        self.assertTrue(out["same"])
        self.assertTrue(out["changed"])
        self.assertTrue(out["otherProject"])

    def test_blocked_storage_falls_back_to_memory_without_throwing(self):
        out = self._run("""
          storageBroken = true;
          project = { project_id: "p1", scan_warnings: ["a"] };
          renderScanWarnings();
          const before = !$("scanWarnings").classList.contains("hidden");
          rememberScanWarningsClosed(scanWarningsStorageKey("p1"), scanWarningsSignature(["a"]));
          renderScanWarnings();
          const afterClose = $("scanWarnings").classList.contains("hidden");
          console.log(JSON.stringify({ before, afterClose }));
        """)
        self.assertTrue(out["before"])
        self.assertTrue(out["afterClose"])

    def test_more_than_three_warnings_show_a_count_line(self):
        out = self._run("""
          project = { project_id: "p1", scan_warnings: ["a", "b", "c", "d", "e"] };
          renderScanWarnings();
          console.log(JSON.stringify({ shown: !$("scanWarnings").classList.contains("hidden") }));
        """)
        self.assertTrue(out["shown"])


if __name__ == "__main__":
    unittest.main()
