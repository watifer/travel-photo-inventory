"""Optional, fully local ONNX image/text embeddings and private project indexes.

No optional vision dependency is imported until the feature is explicitly used.
Model downloads are only performed by :func:`download_vision_model`.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Protocol, Sequence

INDEX_SCHEMA = "vision-embeddings-v1"
DEFAULT_REPOSITORY = "onnx-community/siglip2-base-patch16-224-ONNX"
DEFAULT_CONFIG: dict[str, Any] = {
    "repository": DEFAULT_REPOSITORY,
    "revision": "main",
    "quantization": "q8",
    "image_size": 224,
    "max_length": 64,
    "batch_size": 16,
}


class VisionIndexError(RuntimeError):
    """An optional vision operation could not be completed safely."""


class Embedder(Protocol):
    model_id: str

    def encode_images(self, image_paths: Sequence[Path]) -> Any: ...

    def encode_text(self, texts: Sequence[str]) -> Any: ...


def _numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:
        raise VisionIndexError('Brakuje dodatków wizualnych. Zainstaluj `pip install -e ".[vision]"`.') from exc
    return np


def load_vision_config(config_path: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    """Load the optional ``vision_index`` YAML section, retaining safe defaults."""
    values = dict(DEFAULT_CONFIG)
    path = Path(config_path).expanduser() if config_path else Path(__file__).resolve().parents[1] / "config.yaml"
    if path.is_file() and not path.is_symlink():
        try:
            import yaml
            document = yaml.safe_load(path.read_text(encoding="utf-8"))
            section = document.get("vision_index") if isinstance(document, dict) else None
            if isinstance(section, dict):
                for key in values:
                    if key in section:
                        values[key] = section[key]
        except ImportError:
            pass
        except (OSError, UnicodeError, ValueError):
            pass
    repository = values.get("repository")
    if not isinstance(repository, str) or not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repository):
        values["repository"] = DEFAULT_REPOSITORY
    revision = values.get("revision")
    if not isinstance(revision, str) or not revision or len(revision) > 128:
        values["revision"] = "main"
    quantization = values.get("quantization")
    if not isinstance(quantization, str) or len(quantization) > 32:
        values["quantization"] = "q8"
    for key, default, minimum, maximum in (("image_size", 224, 32, 2048), ("max_length", 64, 8, 512), ("batch_size", 16, 1, 128)):
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            values[key] = default
    return values


def models_root(repository_root: str | os.PathLike[str] | None = None) -> Path:
    root = Path(repository_root).resolve() if repository_root else Path(__file__).resolve().parents[1]
    data = root / "data"
    if data.is_symlink():
        raise VisionIndexError("Katalog data nie może być linkiem symbolicznym.")
    target = data / "models"
    if target.is_symlink():
        raise VisionIndexError("Katalog modeli nie może być linkiem symbolicznym.")
    return target


def model_slug(repository: str) -> str:
    if not isinstance(repository, str) or not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repository):
        raise VisionIndexError("Nieprawidłowa nazwa repozytorium modelu.")
    return repository.replace("/", "--")


def model_dir_for(repository: str | None = None, *, repository_root: str | os.PathLike[str] | None = None) -> Path:
    config = load_vision_config() if repository is None else None
    repo = repository or str(config["repository"])
    return models_root(repository_root) / model_slug(repo)


def _assert_real_directory(path: Path, *, create: bool = False) -> None:
    if path.is_symlink():
        raise VisionIndexError(f"Katalog modelu nie może być linkiem symbolicznym: {path}")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    if path.exists() and not path.is_dir():
        raise VisionIndexError(f"Oczekiwano katalogu modelu: {path}")


def _select_model_files(files: Sequence[str], quantization: str) -> dict[str, str]:
    safe_files = [str(PurePosixPath(name)) for name in files if isinstance(name, str) and not PurePosixPath(name).is_absolute() and ".." not in PurePosixPath(name).parts]
    onnx = [name for name in safe_files if name.casefold().endswith(".onnx") and "/onnx/" in f"/{name.casefold()}/"]
    if not onnx:
        onnx = [name for name in safe_files if name.casefold().endswith(".onnx")]
    q = quantization.casefold().replace("-", "")
    preference = ("q8", "int8", "quantized") if q in {"q8", "int8", "quantized"} else (q, "q8", "int8", "quantized")

    def encoder(kind: str) -> str | None:
        tokens = ("vision", "image") if kind == "image" else ("text", "language")
        candidates = [name for name in onnx if any(token in name.casefold() for token in tokens)]
        if not candidates:
            return None
        def rank(name: str) -> tuple[int, int, int, str]:
            lower = name.casefold()
            quant_rank = next((index for index, marker in enumerate(preference) if marker and marker in lower), len(preference))
            return quant_rank, (0 if "/onnx/" in f"/{lower}/" else 1), len(name), name
        return min(candidates, key=rank)

    selected: dict[str, str] = {}
    for required in ("tokenizer.json", "preprocessor_config.json", "config.json"):
        matches = [name for name in safe_files if PurePosixPath(name).name.casefold() == required]
        if matches:
            selected[required] = min(matches, key=lambda name: (name.count("/"), len(name), name))
    image_file, text_file = encoder("image"), encoder("text")
    if image_file:
        selected["image_model"] = image_file
    if text_file:
        selected["text_model"] = text_file
    missing = [name for name in ("tokenizer.json", "preprocessor_config.json", "config.json", "image_model", "text_model") if name not in selected]
    if missing:
        raise VisionIndexError("Repozytorium modelu nie zawiera wymaganych tokenizer/config oraz enkoderów ONNX (image/text).")
    # External tensor files are downloaded only when they are the obvious data
    # companion of one of the selected ONNX graphs.
    for key in ("image_model", "text_model"):
        model_path = PurePosixPath(selected[key])
        stem = model_path.name[:-5]
        companions = [
            name for name in safe_files
            if name.casefold().endswith(".onnx_data")
            and PurePosixPath(name).parent == model_path.parent
            and (PurePosixPath(name).name.casefold().startswith(stem.casefold()) or len([
                candidate for candidate in safe_files if candidate.casefold().endswith(".onnx") and PurePosixPath(candidate).parent == model_path.parent
            ]) == 1)
        ]
        for companion in companions:
            selected[f"data:{key}:{companion}"] = companion
    return selected


def _local_model_files(directory: Path, config: dict[str, Any]) -> dict[str, str] | None:
    if directory.is_symlink() or not directory.is_dir():
        return None
    try:
        files = [path.relative_to(directory).as_posix() for path in directory.rglob("*") if path.is_file() and not path.is_symlink()]
        selected = _select_model_files(files, str(config["quantization"]))
    except (OSError, VisionIndexError):
        return None
    if any(not (directory / name).is_file() or (directory / name).is_symlink() for name in selected.values()):
        return None
    return selected


def model_id_for(directory: Path, *, config: dict[str, Any] | None = None) -> str:
    cfg = config or load_vision_config()
    files = _local_model_files(directory, cfg)
    if files is None:
        raise VisionIndexError("Lokalny model ONNX nie jest kompletny.")
    return f"{cfg['repository']}@{cfg['revision']}|{files['image_model']}|{files['text_model']}"


def model_status(config_path: str | os.PathLike[str] | None = None, *, repository_root: str | os.PathLike[str] | None = None) -> dict[str, Any]:
    config = load_vision_config(config_path)
    missing = []
    for module in ("numpy", "onnxruntime", "tokenizers", "huggingface_hub"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    try:
        directory = model_dir_for(str(config["repository"]), repository_root=repository_root)
        files = _local_model_files(directory, config)
    except (OSError, VisionIndexError):
        root = Path(repository_root).resolve() if repository_root is not None else Path(__file__).resolve().parents[1]
        directory = root / "data" / "models" / model_slug(str(config["repository"]))
        files = None
    ready = not missing and files is not None
    return {
        "ready": ready,
        "dependencies_installed": not missing,
        "missing_dependencies": missing,
        "model_downloaded": files is not None,
        "repository": config["repository"],
        "model_dir": str(directory),
        "model_id": model_id_for(directory, config=config) if files is not None else None,
        "status": "ready" if ready else "install_required" if missing else "download_required",
    }


def download_vision_model(
    config_path: str | os.PathLike[str] | None = None,
    *,
    repository_root: str | os.PathLike[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    token: str | None = None,
) -> Path:
    """Explicitly download only selected tokenizer/config/ONNX model files."""
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise VisionIndexError('Brakuje pakietu huggingface-hub. Zainstaluj `pip install -e ".[vision]"`.') from exc
    config = load_vision_config(config_path)
    repository = str(config["repository"])
    try:
        files = list_repo_files(repository, revision=str(config["revision"]), token=token)
        selected = _select_model_files(files, str(config["quantization"]))
    except Exception as exc:
        raise VisionIndexError(f"Nie można odczytać listy plików repozytorium modelu: {exc}") from exc
    directory = model_dir_for(repository, repository_root=repository_root)
    root = models_root(repository_root)
    _assert_real_directory(root, create=True)
    _assert_real_directory(directory, create=True)
    file_names = list(dict.fromkeys(selected.values()))
    total = len(file_names)
    for index, name in enumerate(file_names, start=1):
        target = directory.joinpath(*PurePosixPath(name).parts)
        current = directory
        for part in PurePosixPath(name).parts[:-1]:
            current = current / part
            _assert_real_directory(current, create=True)
        if target.is_symlink():
            raise VisionIndexError(f"Plik modelu nie może być linkiem symbolicznym: {target}")
        if not target.is_file():
            try:
                source = Path(hf_hub_download(repository, name, revision=str(config["revision"]), token=token))
                fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".download", dir=target.parent)
                try:
                    with os.fdopen(fd, "wb") as output, source.open("rb") as input_file:
                        shutil.copyfileobj(input_file, output)
                    os.replace(temp_name, target)
                finally:
                    Path(temp_name).unlink(missing_ok=True)
            except Exception as exc:
                raise VisionIndexError(f"Nie udało się pobrać {name}: {exc}") from exc
        if progress_callback:
            progress_callback(index, total, f"Pobrano plik modelu {index}/{total}: {PurePosixPath(name).name}")
    if _local_model_files(directory, config) is None:
        raise VisionIndexError("Pobrany model jest niekompletny.")
    return directory


def _read_json_file(path: Path) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}


def _normalize_rows(values: Any) -> Any:
    np = _numpy()
    array = np.asarray(values, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim > 2:
        array = array[:, 0, :]
    if array.ndim != 2:
        raise VisionIndexError("Model zwrócił nieprawidłowy kształt wektorów.")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (array / norms).astype(np.float32, copy=False)


def _output_index(outputs: Sequence[Any], preferred: Sequence[str]) -> int:
    names = [str(getattr(item, "name", "")).casefold() for item in outputs]
    for wanted in preferred:
        for index, name in enumerate(names):
            if wanted in name:
                return index
    return max(0, len(outputs) - 1)


class OnnxVisionEmbedder:
    """CPU ONNX embedder implementing image and text vector operations."""

    def __init__(self, model_directory: str | os.PathLike[str], *, config: dict[str, Any] | None = None):
        np = _numpy()
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise VisionIndexError('Brakuje dodatków wizualnych. Zainstaluj `pip install -e ".[vision]"`.') from exc
        self.directory = Path(model_directory)
        if self.directory.is_symlink():
            raise VisionIndexError("Katalog modelu nie może być linkiem symbolicznym.")
        self.config = config or load_vision_config()
        files = _local_model_files(self.directory, self.config)
        if files is None:
            raise VisionIndexError("Lokalny model ONNX nie jest kompletny.")
        self.model_id = model_id_for(self.directory, config=self.config)
        self.preprocessor = _read_json_file(self.directory / files["preprocessor_config.json"])
        self.model_config = _read_json_file(self.directory / files["config.json"])
        self.image_size = self._image_size()
        self.image_mean = self._channel_values(self.preprocessor.get("image_mean"), (0.5, 0.5, 0.5))
        self.image_std = self._channel_values(self.preprocessor.get("image_std"), (0.5, 0.5, 0.5))
        self.max_length = self._max_length()
        self.tokenizer = Tokenizer.from_file(str(self.directory / files["tokenizer.json"]))
        self.image_session = ort.InferenceSession(str(self.directory / files["image_model"]), providers=["CPUExecutionProvider"])
        self.text_session = ort.InferenceSession(str(self.directory / files["text_model"]), providers=["CPUExecutionProvider"])
        self.image_inputs = self.image_session.get_inputs()
        self.text_inputs = self.text_session.get_inputs()
        self.image_outputs = self.image_session.get_outputs()
        self.text_outputs = self.text_session.get_outputs()
        self.np = np

    def _image_size(self) -> int:
        for source in (self.preprocessor, self.model_config):
            size = source.get("size") or source.get("image_size") or source.get("vision_config", {}).get("image_size") if isinstance(source, dict) else None
            if isinstance(size, dict):
                size = size.get("height") or size.get("shortest_edge") or size.get("width")
            if isinstance(size, int) and not isinstance(size, bool) and size > 0:
                return size
        return int(self.config.get("image_size", 224))

    @staticmethod
    def _channel_values(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return (float(value),) * 3
        if isinstance(value, (list, tuple)) and value:
            values = [float(item) for item in value]
            if len(values) == 1:
                return (values[0],) * 3
            if len(values) >= 3:
                return tuple(values[:3])
        return default

    def _max_length(self) -> int:
        candidates = (
            self.model_config.get("text_config", {}).get("max_position_embeddings") if isinstance(self.model_config.get("text_config"), dict) else None,
            self.model_config.get("max_position_embeddings"),
            self.config.get("max_length", 64),
        )
        for value in candidates:
            if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 512:
                return value
        return 64

    def encode_images(self, image_paths: Sequence[Path]) -> Any:
        from PIL import Image, ImageOps
        np = self.np
        batches = []
        for path in image_paths:
            if path.is_symlink() or not path.is_file():
                raise VisionIndexError(f"Brak bezpiecznego podglądu zdjęcia: {path.name}")
            try:
                with Image.open(path) as image:
                    rgb = ImageOps.exif_transpose(image).convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
                    array = np.asarray(rgb, dtype=np.float32) / 255.0
                    rgb.close()
            except (OSError, ValueError) as exc:
                raise VisionIndexError(f"Nie można odczytać podglądu {path.name}: {exc}") from exc
            array = (array - np.asarray(self.image_mean, dtype=np.float32)) / np.asarray(self.image_std, dtype=np.float32)
            batches.append(np.transpose(array, (2, 0, 1)))
        if not batches:
            return np.empty((0, 0), dtype=np.float32)
        tensor = np.stack(batches).astype(np.float32, copy=False)
        input_info = next((item for item in self.image_inputs if "pixel" in item.name.casefold() or "image" in item.name.casefold()), self.image_inputs[0])
        output_index = _output_index(self.image_outputs, ("image_embeds", "pooler_output", "image_embedding", "embeddings"))
        result = self.image_session.run([self.image_outputs[output_index].name], {input_info.name: tensor})[0]
        return _normalize_rows(result)

    def encode_text(self, texts: Sequence[str]) -> Any:
        np = self.np
        lowered = [str(text).lower() for text in texts]
        self.tokenizer.enable_truncation(max_length=self.max_length)
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id is None:
            pad_id = 0
        self.tokenizer.enable_padding(length=self.max_length, pad_id=pad_id, pad_token="<pad>")
        encodings = self.tokenizer.encode_batch(lowered)
        ids = np.asarray([item.ids for item in encodings], dtype=np.int64)
        masks = np.asarray([item.attention_mask for item in encodings], dtype=np.int64)
        values: dict[str, Any] = {}
        for item in self.text_inputs:
            name = item.name.casefold()
            source = masks if "mask" in name else ids
            if "type" in name or "segment" in name:
                source = np.zeros_like(ids)
            dtype = str(getattr(item, "type", "")).casefold()
            if "int32" in dtype:
                source = source.astype(np.int32)
            elif "int64" in dtype or not dtype:
                source = source.astype(np.int64)
            values[item.name] = source
        output_index = _output_index(self.text_outputs, ("text_embeds", "pooler_output", "text_embedding", "embeddings"))
        result = self.text_session.run([self.text_outputs[output_index].name], values)[0]
        return _normalize_rows(result)


def create_embedder(config_path: str | os.PathLike[str] | None = None, *, repository_root: str | os.PathLike[str] | None = None) -> OnnxVisionEmbedder:
    config = load_vision_config(config_path)
    directory = model_dir_for(str(config["repository"]), repository_root=repository_root)
    if _local_model_files(directory, config) is None:
        raise VisionIndexError("Lokalny model wizualny nie został pobrany.")
    return OnnxVisionEmbedder(directory, config=config)


def load_embedding_index(path: str | os.PathLike[str], *, model_id: str | None = None) -> dict[str, Any] | None:
    np = _numpy()
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        return None
    try:
        with np.load(target, allow_pickle=False) as archive:
            schema = str(np.asarray(archive["schema_version"]).reshape(()).item())
            stored_model = str(np.asarray(archive["model_id"]).reshape(()).item())
            photo_ids = np.asarray(archive["photo_ids"]).astype(str)
            vectors = _normalize_rows(archive["vectors"])
        if schema != INDEX_SCHEMA or (model_id is not None and stored_model != model_id) or len(photo_ids) != len(vectors):
            return None
        if len(set(photo_ids.tolist())) != len(photo_ids):
            return None
        return {"schema_version": schema, "model_id": stored_model, "photo_ids": photo_ids, "vectors": vectors}
    except (OSError, ValueError, KeyError, EOFError):
        return None


def embedding_map(index: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(index, dict):
        return {}
    return {str(photo_id): vector for photo_id, vector in zip(index.get("photo_ids", []), index.get("vectors", []))}


def save_embedding_index(path: str | os.PathLike[str], model_id: str, values: dict[str, Any]) -> Path:
    np = _numpy()
    target = Path(path)
    if target.is_symlink():
        raise VisionIndexError("Plik indeksu nie może być linkiem symbolicznym.")
    target.parent.mkdir(parents=True, exist_ok=True)
    photo_ids = sorted(values)
    vectors = _normalize_rows(np.stack([values[photo_id] for photo_id in photo_ids])) if photo_ids else np.empty((0, 0), dtype=np.float32)
    fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    temp = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, schema_version=np.asarray(INDEX_SCHEMA), model_id=np.asarray(model_id), photo_ids=np.asarray(photo_ids), vectors=vectors.astype(np.float16))
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def build_project_index(
    project_dir: str | os.PathLike[str],
    *,
    embedder: Embedder | Any | None = None,
    config_path: str | os.PathLike[str] | None = None,
    repository_root: str | os.PathLike[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    np = _numpy()
    supplied_folder = Path(project_dir)
    if supplied_folder.is_symlink():
        raise VisionIndexError("Katalog projektu nie może być linkiem symbolicznym.")
    folder = supplied_folder.resolve(strict=True)
    if not folder.is_dir():
        raise VisionIndexError("Nieprawidłowy katalog projektu.")
    manifest_path = folder / "manifest.json"
    if manifest_path.is_symlink():
        raise VisionIndexError("Manifest projektu nie może być linkiem symbolicznym.")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise VisionIndexError(f"Nie można odczytać manifestu projektu: {exc}") from exc
    photos = manifest.get("photos", []) if isinstance(manifest, dict) else []
    if not isinstance(photos, list):
        raise VisionIndexError("Nieprawidłowa lista zdjęć w manifeście.")
    if embedder is None:
        embedder = create_embedder(config_path, repository_root=repository_root)
    model_id = str(getattr(embedder, "model_id", ""))
    if not model_id:
        raise VisionIndexError("Embedder nie podał identyfikatora modelu.")
    target = folder / "embeddings.npz"
    previous = load_embedding_index(target, model_id=model_id)
    old_map = embedding_map(previous)
    valid_photos = [
        photo for photo in photos
        if isinstance(photo, dict)
        and isinstance(photo.get("photo_id"), str)
        and re.fullmatch(r"[0-9a-f]{12}", photo["photo_id"])
    ]
    current_ids = {photo["photo_id"] for photo in valid_photos}
    values = {photo_id: vector for photo_id, vector in old_map.items() if photo_id in current_ids}
    previous_ids = set(values)
    pending = [photo for photo in valid_photos if photo["photo_id"] not in values]
    changed = len(values) != len(old_map)
    total = len(pending)
    batch_size = int(load_vision_config(config_path).get("batch_size", 16))
    done = 0
    previews = folder / "previews"
    for start in range(0, total, batch_size):
        batch = pending[start:start + batch_size]
        paths = []
        available = []
        for photo in batch:
            photo_id = photo["photo_id"]
            path = previews / f"{photo_id}.jpg"
            if path.is_symlink() or not path.is_file():
                done += 1
                if progress_callback:
                    progress_callback(done, total, f"Brak lokalnego podglądu: {photo_id}")
                continue
            available.append(photo_id)
            paths.append(path)
        if paths:
            vectors = _normalize_rows(embedder.encode_images(paths))
            if len(vectors) != len(available):
                raise VisionIndexError("Liczba wektorów nie zgadza się z liczbą podglądów.")
            for photo_id, vector in zip(available, vectors):
                values[photo_id] = vector
                done += 1
            save_embedding_index(target, model_id, values)
            changed = True
            if progress_callback:
                progress_callback(done, total, f"Indeksowanie wizualne: {done}/{total}")
    if changed or not target.is_file():
        save_embedding_index(target, model_id, values)
    if total == 0 and progress_callback:
        progress_callback(0, 0, "Indeks wizualny jest aktualny.")
    return {"path": str(target), "model_id": model_id, "indexed_count": len(values), "added_count": len(set(values) - previous_ids), "photo_count": len(valid_photos)}


def ensure_project_index(
    project_dir: str | os.PathLike[str],
    *,
    config_path: str | os.PathLike[str] | None = None,
    repository_root: str | os.PathLike[str] | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any] | None:
    """Index only when optional dependencies and a complete local model exist."""
    try:
        status = model_status(config_path, repository_root=repository_root)
        if not status["ready"]:
            return None
        return build_project_index(project_dir, config_path=config_path, repository_root=repository_root, progress_callback=progress_callback)
    except (VisionIndexError, OSError, ValueError):
        return None
