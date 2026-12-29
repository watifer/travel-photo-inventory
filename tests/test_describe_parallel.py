"""Offline tests for parallel run_describe batches (describe_max_workers).

No network: every Gemini call is a fake client. Global _THINKING_REJECTED is isolated per test.
"""

from __future__ import annotations

import io
import itertools
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from photo_inventory.ai.client import AiError
from photo_inventory.ai.config import load_ai_config
from photo_inventory.ai.pipeline import _THINKING_REJECTED, run_describe
from photo_inventory.project_scan import MANIFEST_SCHEMA


class FakeHttpError(Exception):
    def __init__(self, code: int):
        super().__init__(f"synthetic HTTP {code}")
        self.code = code
        self.response = None


class FakeModels:
    def __init__(self, generate):
        self._generate = generate
        self.calls: list[dict] = []
        self._lock = threading.Lock()

    def generate_content(self, **kwargs):
        with self._lock:
            self.calls.append(kwargs)
            number = len(self.calls)
        return self._generate(kwargs, number)


class FakeClient:
    def __init__(self, generate):
        self.models = FakeModels(generate)


def aliases_of(kwargs: dict) -> list[str]:
    found = []
    for part in kwargs["contents"]:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text.startswith("PHOTO_METADATA "):
            found.append(json.loads(text.removeprefix("PHOTO_METADATA "))["alias"])
    return found


_UNIQUE = itertools.count(1)


def valid_response(kwargs: dict, omit: frozenset[str] = frozenset()) -> SimpleNamespace:
    photos = []
    for alias in aliases_of(kwargs):
        if alias in omit:
            continue
        number = next(_UNIQUE)
        photos.append({
            "alias": alias,
            "vision_notes": f"Ujęcie {number} pokazuje osobną scenę nad wodą, ludzi i światło wieczoru {number}.",
        })
    return SimpleNamespace(text=json.dumps({"photos": photos}))


def _write_jpeg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (80, 40), (190, 90, 30))
    image.save(path, format="JPEG")
    image.close()


class DescribeParallelTests(unittest.TestCase):
    def setUp(self):
        self._saved_rejected = set(_THINKING_REJECTED)
        _THINKING_REJECTED.clear()
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.project = self.root / "project"
        self.project.mkdir()
        self.config = self.root / "config.yaml"

    def tearDown(self):
        _THINKING_REJECTED.clear()
        _THINKING_REJECTED.update(self._saved_rejected)
        self.temporary.cleanup()

    def write_config(self, workers: int | None) -> None:
        lines = [
            "model: models/mock-model",
            "batch_size: 10",
            "max_retries: 0",
            "retry_initial_delay_s: 0.1",
            "retry_max_delay_s: 0.2",
        ]
        if workers is not None:
            lines.append(f"describe_max_workers: {workers}")
        self.config.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def write_project(self, count: int) -> list[str]:
        previews = self.project / "previews"
        photos, ids = [], []
        for index in range(1, count + 1):
            photo_id = f"{index:012x}"
            ids.append(photo_id)
            _write_jpeg(previews / f"{photo_id}.jpg")
            photos.append({
                "photo_id": photo_id,
                "relative_path": f"Dzień 1/zdjęcie_{index:03d}.jpg",
                "folder_tags": ["Dzień podróży"],
                "taken_at": "2026-04-05T12:30:00+03:00",
                "dimensions": {"width": 80, "height": 40},
                "orientation": 1,
                "display_orientation": "landscape",
                "gps": {"latitude_decimal_degrees": 23.1, "longitude_decimal_degrees": 56.6, "status": "obecne"},
                "place_label": "Muttrah, Oman",
                "preview_path": f"previews/{photo_id}.jpg",
                "preview_status": "ready",
            })
        manifest = {
            "schema_version": MANIFEST_SCHEMA,
            "project_id": "test-project",
            "source_root": "C:/private/photos",
            "photos": photos,
        }
        (self.project / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return ids

    def run_describe_with(self, client: FakeClient, *, sleep=lambda _delay: None) -> dict:
        with patch("photo_inventory.ai.pipeline.load_api_key", return_value="mock-key"):
            return run_describe(
                "test-project",
                config_path=self.config,
                project_dir=self.project,
                execute=True,
                client=client,
                sleep=sleep,
                stream=io.StringIO(),
            )

    def saved_ids(self) -> list[str]:
        notes = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        return [item["photo_id"] for item in notes["photos"]]

    # 1. Parallel run: warm-up in the main thread, workers for the rest, manifest order preserved.
    def test_parallel_run_warms_first_batch_in_main_thread_and_keeps_manifest_order(self):
        self.write_config(2)
        ids = self.write_project(40)
        threads: list[str] = []

        def generate(kwargs, _number):
            threads.append(threading.current_thread().name)
            return valid_response(kwargs)

        client = FakeClient(generate)
        result = self.run_describe_with(client)

        self.assertEqual(len(client.models.calls), 4)
        self.assertEqual(threads[0], threading.main_thread().name, "batch 1 must be the main-thread warm-up")
        self.assertTrue(all(name != threading.main_thread().name for name in threads[1:]))
        self.assertEqual(result["completed_count"], 40)
        self.assertEqual(result["api_calls"], 4)
        self.assertEqual(self.saved_ids(), ids)

    # 2. workers=1 must never touch ThreadPoolExecutor.
    def test_single_worker_never_creates_thread_pool(self):
        self.write_config(1)
        ids = self.write_project(25)
        client = FakeClient(lambda kwargs, _number: valid_response(kwargs))
        with patch("photo_inventory.ai.pipeline.ThreadPoolExecutor", side_effect=AssertionError("no pool")):
            result = self.run_describe_with(client)
        self.assertEqual(result["completed_count"], 25)
        self.assertEqual(self.saved_ids(), ids)

    # 3. A single batch must never create a pool even with several workers configured.
    def test_single_batch_never_creates_thread_pool(self):
        self.write_config(4)
        ids = self.write_project(5)
        client = FakeClient(lambda kwargs, _number: valid_response(kwargs))
        with patch("photo_inventory.ai.pipeline.ThreadPoolExecutor", side_effect=AssertionError("no pool")):
            result = self.run_describe_with(client)
        self.assertEqual(result["completed_count"], 5)
        self.assertEqual(self.saved_ids(), ids)

    # 4. Config: default 2, clamp 1–6, read only from the top-level AI section.
    def test_describe_max_workers_defaults_clamps_and_ignores_other_sections(self):
        def load(text: str):
            self.config.write_text(text, encoding="utf-8")
            return load_ai_config(self.config).describe_max_workers

        self.assertEqual(load("model: models/mock-model\n"), 2)
        self.assertEqual(load("model: models/mock-model\ndescribe_max_workers: 0\n"), 1)
        self.assertEqual(load("model: models/mock-model\ndescribe_max_workers: 99\n"), 6)
        self.assertEqual(load("model: models/mock-model\ndescribe_max_workers: 3\n"), 3)
        self.assertEqual(load("model: models/mock-model\ntts:\n  describe_max_workers: 5\n"), 2)
        self.assertEqual(load("model: models/mock-model\nrender:\n  describe_max_workers: 5\n"), 2)
        with self.assertRaises(AiError):
            load("model: models/mock-model\ndescribe_max_workers: true\n")

    # 5. Parse error in a worker is not fatal: the batch becomes missing and single retries recover it.
    def test_parse_error_in_worker_marks_batch_missing_and_single_retry_recovers(self):
        self.write_config(2)
        ids = self.write_project(20)

        def generate(kwargs, number):
            aliases = aliases_of(kwargs)
            if len(aliases) == 10 and number == 2:
                return SimpleNamespace(text="{nie jest json")
            return valid_response(kwargs)

        client = FakeClient(generate)
        result = self.run_describe_with(client)

        single_calls = [call for call in client.models.calls if len(aliases_of(call)) == 1]
        self.assertEqual(len(single_calls), 10)
        self.assertEqual(result["completed_count"], 20)
        self.assertEqual(self.saved_ids(), ids)

    # 6. Hard error (401) inside a worker stops the run and propagates; earlier batches stay saved.
    def test_hard_error_in_worker_propagates_and_keeps_saved_batches(self):
        self.write_config(2)
        self.write_project(30)

        def generate(kwargs, number):
            if number == 1:
                return valid_response(kwargs)
            raise FakeHttpError(401)

        client = FakeClient(generate)
        with self.assertRaises(AiError):
            self.run_describe_with(client)

        notes = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        self.assertEqual(len(notes["photos"]), 10, "batch 1 is persisted before the failing batches")
        self.assertLessEqual(len(client.models.calls), 3)

    # 7. Exhausted 429 inside a worker propagates instead of being reported as a skipped photo.
    def test_exhausted_rate_limit_in_worker_propagates(self):
        self.write_config(2)
        self.write_project(20)

        def generate(kwargs, number):
            if number == 1:
                return valid_response(kwargs)
            raise FakeHttpError(429)

        client = FakeClient(generate)
        with self.assertRaises(AiError):
            self.run_describe_with(client)
        notes = json.loads((self.project / "vision_notes.json").read_text(encoding="utf-8"))
        self.assertEqual(len(notes["photos"]), 10)

    # 8. Regression: a hard error during the single-photo retry is no longer swallowed as "skipped".
    def test_hard_error_during_single_retry_propagates_instead_of_skipping(self):
        self.write_config(1)
        self.write_project(10)
        omitted_alias = {}

        def generate(kwargs, number):
            aliases = aliases_of(kwargs)
            if number == 1:
                omitted_alias["alias"] = aliases[0]
                return valid_response(kwargs, omit=frozenset({aliases[0]}))
            raise FakeHttpError(401)

        client = FakeClient(generate)
        with self.assertRaises(AiError):
            self.run_describe_with(client)
        self.assertEqual(len(client.models.calls), 2)


if __name__ == "__main__":
    unittest.main()
