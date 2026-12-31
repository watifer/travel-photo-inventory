"""Regression: the Settings modal's Google Maps key handlers must find their status helpers.

Offline only. The node check runs the real extracted function on local values; nothing touches the network.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

UI_PATH = Path(__file__).resolve().parents[1] / "photo_inventory" / "creator_ui.html"
HELPERS = ("mapsKeyStatusText", "cloudKeyStatusText")


def _ui() -> str:
    return UI_PATH.read_text(encoding="utf-8")


def _scripts() -> list[str]:
    return re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", _ui(), re.S)


def _function_source(script: str, name: str) -> str:
    """Return the full text of `function name(...) { ... }` using brace matching."""
    match = re.search(rf"function {name}\(", script)
    if not match:
        raise AssertionError(f"function {name} is not defined in any inline script")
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


class SettingsHelperDefinitionTests(unittest.TestCase):
    def test_maps_status_helper_is_defined_exactly_once_in_the_inline_script(self):
        definitions = sum(len(re.findall(rf"function {name}\(", body)) for body in _scripts() for name in HELPERS[:1])
        self.assertEqual(definitions, 1)

    def test_every_settings_status_helper_call_has_a_definition(self):
        scripts = "\n".join(_scripts())
        for name in HELPERS:
            self.assertIn(f"function {name}(", scripts, f"{name} is called but not defined")
        handler_lines = [line for line in _ui().splitlines() if "KeyStatus" in line or "clearGoogleMapsKey" in line]
        self.assertTrue(any("mapsKeyStatusText(" in line for line in handler_lines))
        for name in HELPERS:
            self.assertTrue(
                any(f"{name}(" in line for line in handler_lines),
                f"{name} is not called from the settings handlers",
            )

    def test_settings_handlers_are_wired(self):
        text = _ui()
        self.assertIn('$("clearGoogleMapsKey").onclick', text)
        self.assertIn('$("saveSettings").onclick', text)
        self.assertIn('$("googleMapsKeyStatus").textContent = mapsKeyStatusText(', text)


@unittest.skipUnless(shutil.which("node"), "node is not installed")
class MapsKeyStatusTextRuntimeTests(unittest.TestCase):
    def _run(self, cases: dict[str, str]) -> dict[str, str]:
        source = _function_source("\n".join(_scripts()), "mapsKeyStatusText")
        script = source + "\nconst cases = " + json.dumps(cases) + ";\n" + (
            "const out = {};\n"
            "for (const [key, raw] of Object.entries(cases)) out[key] = mapsKeyStatusText(JSON.parse(raw));\n"
            "process.stdout.write(JSON.stringify(out));\n"
        )
        result = subprocess.run(["node", "-e", script], capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_returns_expected_text_for_each_server_shape(self):
        out = self._run({
            "null": "null",
            "unset": json.dumps({"set": False, "masked": None}),
            "set": json.dumps({"set": True, "masked": "AIza...1234"}),
        })
        self.assertEqual(out["null"], "Nieustawiony")
        self.assertEqual(out["unset"], "Nieustawiony")
        self.assertEqual(out["set"], "Zapisany (AIza...1234)")


if __name__ == "__main__":
    unittest.main()
