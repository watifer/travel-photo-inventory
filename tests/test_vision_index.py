from __future__ import annotations

import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from photo_inventory import vision_index


def _make_ready_model(directory: Path) -> None:
    files = {
        "onnx/vision_model_q8.onnx": b"vision-graph",
        "onnx/text_model_q8.onnx": b"text-graph",
        "tokenizer.json": b"{}",
        "tokenizer_config.json": json.dumps({
            "pad_token": {"content": "<pad>"}, "pad_token_id": 0,
            "eos_token": {"content": "</s>"}, "eos_token_id": 2,
            "model_max_length": 5,
        }).encode(),
        "preprocessor_config.json": b"{}",
        "config.json": b"{}",
    }
    for name, content in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    selected = vision_index._select_model_files(list(files), "q8")
    marker = {
        "schema_version": "vision-model-ready-v1",
        "repository": vision_index.DEFAULT_REPOSITORY,
        "revision": "main",
        "quantization": "q8",
        "files": selected,
        "sizes": {name: (directory / name).stat().st_size for name in set(selected.values())},
    }
    (directory / "model_ready.json").write_text(json.dumps(marker), encoding="utf-8")


class VisionIndexOfflineTests(unittest.TestCase):
    def test_model_file_selection_is_restricted_to_minimal_onnx_assets(self) -> None:
        files = [
            "onnx/vision_model_q8.onnx", "onnx/text_model_q8.onnx",
            "onnx/vision_model_fp16.onnx", "onnx/text_model_q4f16.onnx",
            "onnx/vision_model_bnb4.onnx", "onnx/vision_model_q8.onnx_data",
            "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "config.json", "README.md",
            "../../outside.onnx", "/absolute/model.onnx", "pytorch_model.bin",
        ]
        selected = vision_index._select_model_files(files, "q8")
        self.assertEqual(selected["vision_model"], "onnx/vision_model_q8.onnx")
        self.assertEqual(selected["text_model"], "onnx/text_model_q8.onnx")
        standard = vision_index._select_model_files([
            "vision_model.onnx", "text_model.onnx", "vision_model_fp16.onnx", "text_model_bnb4.onnx",
            "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "config.json",
        ])
        self.assertEqual(standard["vision_model"], "vision_model.onnx")
        self.assertEqual(standard["text_model"], "text_model.onnx")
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
            self.assertEqual(result["image_min_similarity"], 0.77)
            self.assertEqual(result["image_top_margin"], 0.065)
            self.assertEqual(result["text_min_similarity"], 0.088)
            self.assertEqual(result["text_top_margin"], 0.045)
            self.assertEqual(result["text_max_per_burst_gallery"], 3)
            self.assertEqual(result["text_max_per_burst_alternatives"], 2)
            self.assertEqual(result["text_query_template"], "zdjęcie przedstawiające {query}")
            self.assertEqual(result["lexical_bonus"], 0.06)
            self.assertEqual(result["same_moment_window_minutes"], 60)
            self.assertEqual(result["same_moment_geo_radius_m"], 3000.0)
            self.assertEqual(result["same_moment_max_results"], 36)
            self.assertEqual(result["similar_geo_boost_weight"], 0.025)

    def test_same_moment_and_geo_config_values_are_cast_and_validated(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "config.yaml"
            config.write_text(
                "vision_index:\n"
                "  same_moment_window_minutes: 120\n"
                "  same_moment_geo_radius_m: 1250\n"
                "  same_moment_max_results: 48\n"
                "  similar_geo_boost_weight: 0.4\n",
                encoding="utf-8",
            )
            result = vision_index.load_vision_config(config)
            self.assertEqual(result["same_moment_window_minutes"], 120)
            self.assertEqual(result["same_moment_geo_radius_m"], 1250.0)
            self.assertIsInstance(result["same_moment_geo_radius_m"], float)
            self.assertEqual(result["same_moment_max_results"], 48)
            self.assertEqual(result["similar_geo_boost_weight"], 0.4)

            invalid_values = (
                ("same_moment_window_minutes", "4", 60),
                ("same_moment_window_minutes", "361", 60),
                ("same_moment_window_minutes", "5.0", 60),
                ("same_moment_window_minutes", "true", 60),
                ("same_moment_geo_radius_m", "99", 3000.0),
                ("same_moment_geo_radius_m", "50001", 3000.0),
                ("same_moment_geo_radius_m", ".nan", 3000.0),
                ("same_moment_geo_radius_m", "true", 3000.0),
                ("same_moment_max_results", "0", 36),
                ("same_moment_max_results", "201", 36),
                ("same_moment_max_results", "2.0", 36),
                ("same_moment_max_results", "false", 36),
                ("similar_geo_boost_weight", "-0.01", 0.025),
                ("similar_geo_boost_weight", "1.01", 0.025),
                ("similar_geo_boost_weight", ".nan", 0.025),
                ("similar_geo_boost_weight", "true", 0.025),
            )
            for key, value, expected in invalid_values:
                with self.subTest(key=key, value=value):
                    config.write_text(f"vision_index:\n  {key}: {value}\n", encoding="utf-8")
                    result = vision_index.load_vision_config(config)
                    self.assertEqual(result[key], expected)

    def test_text_max_per_burst_config_rejects_nonpositive_and_boolean_values(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "config.yaml"
            for invalid in ("0", "-2", "true", "false"):
                with self.subTest(invalid=invalid):
                    config.write_text(
                        "vision_index:\n"
                        f"  text_max_per_burst_gallery: {invalid}\n"
                        f"  text_max_per_burst_alternatives: {invalid}\n",
                        encoding="utf-8",
                    )
                    result = vision_index.load_vision_config(config)
                    self.assertEqual(result["text_max_per_burst_gallery"], 3)
                    self.assertEqual(result["text_max_per_burst_alternatives"], 2)
            config.write_text(
                "vision_index:\n  text_max_per_burst_gallery: 4\n  text_max_per_burst_alternatives: 7\n",
                encoding="utf-8",
            )
            result = vision_index.load_vision_config(config)
            self.assertEqual(result["text_max_per_burst_gallery"], 4)
            self.assertEqual(result["text_max_per_burst_alternatives"], 7)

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
            for photo_id in ("aaaaaaaaaaaa", "bbbbbbbbbbbb", "cccccccccccc"):
                Image.new("RGB", (8, 8), (80, 120, 160)).save(folder / "previews" / f"{photo_id}.jpg", format="JPEG")
            (folder / "manifest.json").write_text(json.dumps({"photos": [
                {"photo_id": "aaaaaaaaaaaa"}, {"photo_id": "bbbbbbbbbbbb"},
                {"photo_id": "cccccccccccc", "media_type": "video"},
            ]}), encoding="utf-8")
            embedder = MockEmbedder()
            first = vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(first["indexed_count"], 3)  # unavailable source video falls back to its valid project thumbnail
            index = vision_index.load_embedding_index(folder / "embeddings.npz", model_id="synthetic-v1")
            self.assertEqual(index["vectors"].shape, (3, 2))
            self.assertEqual(index["vectors"].dtype, np.float32)
            project_cache_key = f"test-{folder.name}"
            cached_one = vision_index.load_cached_embedding_index(project_cache_key, folder / "embeddings.npz", model_id="synthetic-v1")
            cached_two = vision_index.load_cached_embedding_index(project_cache_key, folder / "embeddings.npz", model_id="synthetic-v1")
            self.assertIs(cached_one, cached_two)
            with np.load(folder / "embeddings.npz", allow_pickle=False) as archive:
                self.assertEqual(archive["vectors"].dtype, np.float16)
                self.assertTrue(archive["photo_ids"].dtype.kind == "U")
                self.assertTrue(archive["model_id"].dtype.kind == "U")
            self.assertIsNone(vision_index.load_embedding_index(folder / "embeddings.npz", model_id="different"))
            second = vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(second["added_count"], 0)
            self.assertEqual(len(embedder.calls), 2)

            third_id = "cccccccccccc"
            (folder / "previews" / f"{third_id}.jpg").write_bytes(b"broken jpeg")
            (folder / "manifest.json").write_text(json.dumps({"photos": [
                {"photo_id": "bbbbbbbbbbbb"}, {"photo_id": third_id},
            ]}), encoding="utf-8")
            new_embedder = MockEmbedder()
            new_embedder.model_id = "synthetic-v2"
            warnings = []
            rebuilt = vision_index.build_project_index(
                folder, embedder=new_embedder,
                progress_callback=lambda _done, _total, message: warnings.append(message),
            )
            self.assertEqual(rebuilt["added_count"], 1)
            self.assertEqual(rebuilt["indexed_count"], 1)
            self.assertTrue(any("niedostępny podgląd lub klip" in message for message in warnings))
            rebuilt_index = vision_index.load_embedding_index(folder / "embeddings.npz", model_id="synthetic-v2")
            self.assertEqual(rebuilt_index["photo_ids"].tolist(), ["bbbbbbbbbbbb"])

    def test_legacy_embedding_index_without_fingerprints_is_rebuilt(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Optional numpy is not installed; exercised with [vision] extra")

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            (folder / "previews").mkdir()
            photo_id = "aaaaaaaaaaaa"
            Image.new("RGB", (8, 8), "orange").save(folder / "previews" / f"{photo_id}.jpg")
            (folder / "manifest.json").write_text(json.dumps({"photos": [{"photo_id": photo_id}]}), encoding="utf-8")
            np.savez_compressed(folder / "embeddings.npz", schema_version=np.asarray(vision_index.INDEX_SCHEMA),
                                model_id=np.asarray("legacy-mock"), photo_ids=np.asarray([photo_id]),
                                vectors=np.asarray([[0.0, 1.0]], dtype=np.float16))
            class MockEmbedder:
                model_id = "legacy-mock"
                def __init__(self): self.calls = 0
                def encode_images(self, paths):
                    self.calls += 1
                    return np.asarray([[1.0, 0.0] for _ in paths], dtype=np.float32)
            embedder = MockEmbedder()
            vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(embedder.calls, 1)
            migrated = vision_index.load_embedding_index(folder / "embeddings.npz")
            self.assertEqual(len(migrated["fingerprints"]), 1)
            self.assertNotEqual(migrated["vectors"][0].tolist(), [0.0, 1.0])

    def test_video_index_averages_separate_frames_fingerprints_and_drops_orphans(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Optional numpy is not installed; exercised with [vision] extra")

        from PIL import Image
        from photo_inventory.video_frames import extract_video_keyframes

        class MockEmbedder:
            model_id = "video-mock"
            def __init__(self): self.calls = []
            def encode_images(self, paths):
                self.calls.append([Path(path).name for path in paths])
                return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)[:len(paths)]

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            source = folder / "source"
            source.mkdir()
            clip = source / "clip.mp4"
            clip.write_bytes(b"fake source")
            (folder / "previews").mkdir()
            video_id = "aaaaaaaaaaaa"
            thumb = folder / "previews" / f"{video_id}.jpg"
            Image.new("RGB", (16, 16), "red").save(thumb)
            (folder / "manifest.json").write_text(json.dumps({
                "source_root": str(source), "photos": [{"photo_id": video_id, "media_type": "video",
                    "relative_path": "clip.mp4", "duration_s": 12.0, "preview_path": f"previews/{video_id}.jpg"}]
            }), encoding="utf-8")
            embedder = MockEmbedder()
            frames = [Image.new("RGB", (10, 10), "red"), Image.new("RGB", (10, 10), "blue")]
            with patch("photo_inventory.video_frames.extract_video_keyframes", return_value=(frames, None)) as extraction:
                result = vision_index.build_project_index(folder, embedder=embedder)
            extraction.assert_called_once()
            self.assertEqual(result["indexed_count"], 1)
            self.assertTrue(all("triptych" not in name for name in embedder.calls[0]))
            self.assertEqual(len(embedder.calls[0]), 2)
            vector = vision_index.embedding_map(vision_index.load_embedding_index(folder / "embeddings.npz"))[video_id]
            self.assertAlmostEqual(float(vector[0]), 2 ** -0.5, places=3)
            self.assertAlmostEqual(float(vector[1]), 2 ** -0.5, places=3)
            with np.load(folder / "embeddings.npz", allow_pickle=False) as archive:
                self.assertTrue(archive["fingerprints"][0])
            # Existing fingerprint avoids any FFmpeg/model work on unchanged clips.
            with patch("photo_inventory.video_frames.extract_video_keyframes", side_effect=AssertionError("should not decode unchanged media")):
                second = vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(second["added_count"], 0)
            self.assertEqual(len(embedder.calls), 1)
            clip.write_bytes(b"changed source")
            with patch("photo_inventory.video_frames.extract_video_keyframes", return_value=([Image.new("RGB", (10, 10), "green")], None)):
                vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(len(embedder.calls), 2)
            (folder / "manifest.json").write_text(json.dumps({"source_root": str(source), "photos": []}), encoding="utf-8")
            removed = vision_index.build_project_index(folder, embedder=embedder)
            self.assertEqual(removed["indexed_count"], 0)
            self.assertEqual(vision_index.embedding_map(vision_index.load_embedding_index(folder / "embeddings.npz")), {})
            for frame in frames: frame.close()

    def test_model_download_writes_ready_marker_only_after_all_files(self) -> None:
        file_contents = {
            "onnx/vision_model_q8.onnx": b"vision bytes",
            "onnx/text_model_q8.onnx": b"text bytes",
            "tokenizer.json": b"{}",
            "tokenizer_config.json": b"{\"eos_token_id\":2}",
            "preprocessor_config.json": b"{}",
            "config.json": b"{}",
        }
        files = list(file_contents)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "hf-cache"
            cache.mkdir()
            for name, content in file_contents.items():
                target = cache / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)

            hub = types.SimpleNamespace(
                list_repo_files=lambda *_args, **_kwargs: files,
                hf_hub_download=lambda _repo, name, **_kwargs: str(cache / name),
            )
            progress = []
            with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict("os.environ", {"HF_HUB_OFFLINE": "0"}):
                directory = vision_index.download_vision_model(repository_root=root, progress_callback=lambda *event: progress.append(event))
            marker = directory / "model_ready.json"
            self.assertTrue(marker.is_file())
            self.assertIsNotNone(vision_index._local_model_files(directory, vision_index.load_vision_config()))
            self.assertTrue(any("B" in event[2] for event in progress))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cache = root / "hf-cache"
            cache.mkdir()
            for name, content in file_contents.items():
                target = cache / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            calls = []

            def interrupted(_repo, name, **_kwargs):
                calls.append(name)
                if len(calls) == 2:
                    raise OSError("synthetic interrupted transfer")
                return str(cache / name)

            hub = types.SimpleNamespace(list_repo_files=lambda *_args, **_kwargs: files, hf_hub_download=interrupted)
            with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict("os.environ", {"HF_HUB_OFFLINE": "0"}):
                with self.assertRaises(vision_index.VisionIndexError):
                    vision_index.download_vision_model(repository_root=root)
            incomplete = vision_index.model_dir_for(repository_root=root)
            self.assertFalse((incomplete / "model_ready.json").exists())
            self.assertIsNone(vision_index._local_model_files(incomplete, vision_index.load_vision_config()))

    def test_hf_hub_offline_never_requests_repo_listing(self) -> None:
        called = []
        hub = types.SimpleNamespace(
            list_repo_files=lambda *_args, **_kwargs: called.append("listing"),
            hf_hub_download=lambda *_args, **_kwargs: called.append("download"),
        )
        with tempfile.TemporaryDirectory() as temporary:
            with patch.dict(sys.modules, {"huggingface_hub": hub}), patch.dict("os.environ", {"HF_HUB_OFFLINE": "1"}):
                with self.assertRaisesRegex(vision_index.VisionIndexError, "HF_HUB_OFFLINE"):
                    vision_index.download_vision_model(repository_root=temporary)
        self.assertEqual(called, [])

    def test_text_query_ranks_all_project_photos_with_synthetic_vectors(self) -> None:
        from photo_inventory.creator_alternatives import rank_alternatives

        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            photos = {
                "aaaaaaaaaaaa": {"photo_id": "aaaaaaaaaaaa", "relative_path": "source.jpg"},
                "bbbbbbbbbbbb": {"photo_id": "bbbbbbbbbbbb", "relative_path": "very-different.jpg"},
                "cccccccccccc": {"photo_id": "cccccccccccc", "relative_path": "still-different.jpg"},
                "dddddddddddd": {"photo_id": "dddddddddddd", "relative_path": "unrelated.jpg", "folder_tags": ["Muzeum Narodowe"]},
            }
            result = rank_alternatives(
                "trip", "aaaaaaaaaaaa", folder, photos, {"episodes": []}, "Muzeum Narodowe",
                embeddings={
                    "aaaaaaaaaaaa": [1.0, 0.0],
                    "bbbbbbbbbbbb": [0.04, (1.0 - 0.04**2) ** 0.5],
                    "cccccccccccc": [0.15, (1.0 - 0.15**2) ** 0.5],
                    "dddddddddddd": [0.02, (1.0 - 0.02**2) ** 0.5],
                },
                query_embedding=[1.0, 0.0],
                vision_config={"text_min_similarity": 0.10, "lexical_bonus": 0.06},
            )
            ids = [card["photo_id"] for card in result["similar"]]
            self.assertNotIn("bbbbbbbbbbbb", ids)  # SigLIP cosine 0.04 is below threshold.
            self.assertIn("cccccccccccc", ids)  # Raw cosine 0.15 passes threshold.
            self.assertIn("dddddddddddd", ids)  # LEX admits matching tags despite a below-threshold cosine.
            lexical_card = next(card for card in result["similar"] if card["photo_id"] == "dddddddddddd")
            self.assertEqual(lexical_card["match_source"], "lexical")
            self.assertEqual(lexical_card["similarity"], 0.02)

    def test_optional_imports_are_lazy_for_module_and_creator(self) -> None:
        optional = {name: None for name in ("numpy", "onnxruntime", "tokenizers", "huggingface_hub")}
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, optional):
            reloaded = importlib.reload(vision_index)
            from photo_inventory.creator_web import CreatorApp
            app = CreatorApp(temporary)
            status = app.vision_status()
            self.assertFalse(status["dependencies_installed"])
            self.assertIsNotNone(reloaded)

    def test_embedder_loads_text_and_vision_sessions_independently(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("Exercise lazy session behavior with optional [vision] extra")

        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary)
            _make_ready_model(model_dir)
            cache_before = dict(vision_index._SESSION_CACHE)
            with patch.dict(sys.modules, {"onnxruntime": None, "tokenizers": None}):
                embedder = vision_index.OnnxVisionEmbedder(model_dir)
                self.assertEqual(vision_index._SESSION_CACHE, cache_before)
                self.assertIsNone(embedder._tokenizer)

            calls = []
            captured = {}

            class FakeInput:
                def __init__(self, name):
                    self.name = name
                    self.type = "tensor(int64)"

            class FakeOutput:
                name = "text_embeds"

            class FakeSession:
                def __init__(self, path, providers):
                    self.path = path
                    calls.append(Path(path).name)

                def get_inputs(self):
                    if "text_model" in self.path:
                        return [FakeInput("input_ids"), FakeInput("attention_mask")]
                    return [FakeInput("pixel_values")]

                def get_outputs(self):
                    return [FakeOutput()]

                def run(self, _names, values):
                    captured.update(values)
                    count = len(next(iter(values.values())))
                    return [np.asarray([[1.0, 0.0] for _ in range(count)], dtype=np.float32)]

            class FakeEncoding:
                def __init__(self, ids):
                    self.ids = ids

            class FakeTokenizer:
                @classmethod
                def from_file(cls, _path):
                    return cls()

                def token_to_id(self, token):
                    return {"<pad>": 0, "</s>": 2}.get(token)

                def enable_truncation(self, **_kwargs):
                    pass

                def encode_batch(self, texts):
                    self.seen_texts = texts
                    captured["texts"] = texts
                    return [FakeEncoding([7, 2, 2, 8]) for _ in texts]

            ort = types.SimpleNamespace(InferenceSession=FakeSession)
            tokenizers = types.SimpleNamespace(Tokenizer=FakeTokenizer)
            with patch.object(vision_index, "_SESSION_CACHE", {}), patch.dict(sys.modules, {"onnxruntime": ort, "tokenizers": tokenizers}):
                embedder = vision_index.OnnxVisionEmbedder(model_dir)
                embedder.encode_text(["ŻÓŁĆ"])
                self.assertEqual(calls, ["text_model_q8.onnx"])
                self.assertEqual(captured["texts"], ["zdjęcie przedstawiające żółć"])
                embedder.encode_text(["wielbłąd", "Na zdjęciu ŻÓŁĆ", "zdjecie kościół", "A PHOTO of a beach", "na zdjeciu kot"])
                self.assertEqual(captured["texts"], [
                    "zdjęcie przedstawiające wielbłąd",
                    "na zdjęciu żółć",
                    "zdjecie kościół",
                    "a photo of a beach",
                    "na zdjeciu kot",
                ])
                self.assertEqual(captured["input_ids"].tolist(), [[7, 8, 2, 0, 0]] * 5)
                self.assertEqual(captured["attention_mask"].tolist(), [[1, 1, 1, 0, 0]] * 5)

    def test_status_does_not_trigger_model_download(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(vision_index, "models_root", return_value=Path(temporary) / "models"):
                status = vision_index.model_status(repository_root=temporary)
            self.assertFalse(status["model_downloaded"])
            self.assertIn(status["status"], {"install_required", "download_required"})


if __name__ == "__main__":
    unittest.main()
