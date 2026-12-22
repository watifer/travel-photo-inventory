from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

UI_PATH = Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html"


def _ui() -> str:
    return UI_PATH.read_text(encoding="utf-8")


def _scripts() -> list[str]:
    return re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", _ui(), re.S)


class SceneDurationStepTests(unittest.TestCase):
    def test_scene_duration_input_accepts_tenths(self):
        html = _ui()
        self.assertIn('time.step = ".1";', html)
        self.assertNotIn('time.step = ".5";', html)


class NewProjectNameTests(unittest.TestCase):
    def test_picking_a_folder_does_not_fill_the_project_name(self):
        html = _ui()
        pick = html[html.index("async function pick(mode, inputId)"):]
        pick = pick[:pick.index("\n      }\n") + 1]
        self.assertIn("$(inputId).value = j.result.path;", pick)
        self.assertNotIn('$("projectName").value =', pick)
        self.assertNotIn("j.result.name", pick)

    def test_creating_a_project_requires_a_name_and_focuses_the_field(self):
        html = _ui()
        start = html.index('$("createBtn").onclick = async () => {')
        handler = html[start:start + 2500]
        self.assertIn("if (!state.project_name) {", handler)
        self.assertIn("Podaj nazwę projektu, aby przejść dalej.", handler)
        self.assertIn('$("projectName").focus();', handler)
        self.assertLess(handler.index("if (!state.project_name)"), handler.index("const r = await api(\"/api/projects\""))

    def test_opening_saved_projects_still_loads_the_stored_name(self):
        self.assertIn('$("projectName").value = s.project_name || project.title || "";', _ui())

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_inline_scripts_pass_node_syntax_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index, body in enumerate(_scripts()):
                path = Path(tmp) / f"block{index}.js"
                path.write_text(body, encoding="utf-8")
                result = subprocess.run(["node", "--check", str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
