from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from photo_inventory import vision_index


class VisionIndexOfflineTests(unittest.TestCase):
    def test_model_file_selection_is_restricted_to_minimal_onnx_assets(self) -> None:
        files = [
            "onnx/vision_model_q8.onnx", "onnx/text_model_q8.onnx",
            "onnx/vision_model_q8.onnx_data", "tokenizer.json",
            "preprocessor_config.json", "config.json", "README.md",
            "../../outside.onnx", "/absolute/model.onnx", "pytorch_model.bin",
        ]
        selected = vision_index._select_model_files(files, "q8")
        self.assertEqual(selected["image_model"], "onnx/vision_model_q8.onnx")
        self.assertEqual(selected["text_model"], "onnx/text_model_q8.onnx")
        self.assertNotIn("README.md", selected.values())
        self.assertNotIn("../../outside.onnx", selected.values())
        self.assertNotIn("/absolute/model.onnx", selected.values())
        self.assertNotIn("pytorch_model.bin", selected.values())

    def test_config_validation_keeps_safe_defaults_offline(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "config.yaml"
            config.write_text(
                "vision_index:\n  repository: '../bad/repo'\n  revision: ''\n  batch_size: 999\n  image_size: 256\n",
                encoding="utf-8",
            )
            with patch.dict("sys.modules", {"yaml": None}):
                result = vision_index.load_vision_config(config)
            self.assertEqual(result["repository"], vision_index.DEFAULT_REPOSITORY)
            self.assertEqual(result["batch_size"], 16)
            self.assertEqual(result["image_size"], 224)

    def test_index_persistence_incremental_and_model_mismatch(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Optional numpy is not installed; exercised with [vision] extra")

        class MockEmbedder:
            model_id = "synthetic-v1"

            def __init__(self):
                self.calls: list[list[str]] = []

            def encode_images(self, paths):
                self.calls.append([Path(path).stem for path in paths])
                return np.asarray([[1.0, 0.0] for _ in paths], dtype=np.float32)

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "previews").mkdir()
            for photo_id in ("aaaaaaaaaaaa", "bbbbbbbbbbbb"):
                (folder / "previews" / f"{photo_id}.jpg").write_bytes(b"synthetic preview placeholder")
            (folder / "manifest.json").write_text(json.dumps({"photos": [
                {"photo_id": "aaaaaaaaaaaa"}, {"photo_id": "bbbbbbbbbbbb"},
            ]}), encoding="utf-8")
            embedder = MockEmbedder()
            first = vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(first["indexed_count"], 2)
            index = vision_index.load_embedding_index(folder / "embeddings.npz", model_id="synthetic-v1")
            self.assertEqual(index["vectors"].shape, (2, 2))
            self.assertIsNone(vision_index.load_embedding_index(folder / "embeddings.npz", model_id="different"))
            second = vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(second["added_count"], 0)
            self.assertEqual(len(embedder.calls), 1)

    def test_text_query_ranks_all_project_photos_with_synthetic_vectors(self) -> None:
        from photo_inventory.creator_alternatives import rank_alternatives

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            photos = {
                "aaaaaaaaaaaa": {"photo_id": "aaaaaaaaaaaa", "relative_path": "source.jpg"},
                "bbbbbbbbbbbb": {"photo_id": "bbbbbbbbbbbb", "relative_path": "unlabeled.jpg"},
                "cccccccccccc": {"photo_id": "cccccccccccc", "relative_path": "other.jpg"},
            }
            result = rank_alternatives(
                "trip", "aaaaaaaaaaaa", folder, photos, {"episodes": []}, "coś spoza nazw",
                embeddings={"aaaaaaaaaaaa": [1.0, 0.0], "bbbbbbbbbbbb": [0.98, 0.02], "cccccccccccc": [0.0, 1.0]},
                query_embedding=[1.0, 0.0],
            )
            self.assertEqual([card["photo_id"] for card in result["similar"]], ["bbbbbbbbbbbb"])

    def test_status_does_not_trigger_model_download(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(vision_index, "models_root", return_value=Path(temporary) / "models"):
                status = vision_index.model_status(repository_root=temporary)
            self.assertFalse(status["model_downloaded"])
            self.assertIn(status["status"], {"install_required", "download_required"})


if __name__ == "__main__":
    unittest.main()
