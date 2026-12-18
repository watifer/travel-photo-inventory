"""Optional, fully local ONNX image/text embeddings and private project indexes.

No optional vision dependency is imported until the feature is explicitly used.
Model downloads are only performed by :func:`download_vision_model`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import re
import tempfile
import threading
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Protocol, Sequence

INDEX_SCHEMA = "vision-embeddings-v1"
DEFAULT_REPOSITORY = "onnx-community/siglip2-base-patch16-224-ONNX"
_SESSION_CACHE: dict[tuple[str, str, str], Any] = {}
_SESSION_CACHE_LOCK = threading.Lock()

DEFAULT_CONFIG: dict[str, Any] = {
    "repository": DEFAULT_REPOSITORY,
    "revision": "main",
    "quantization": "q8",
    "image_size": 224,
    "max_length": 64,
    "batch_size": 16,
    "duplicate_threshold": 0.94,
    "image_min_similarity": 0.77,
    "image_top_margin": 0.065,
    "text_min_similarity": 0.088,
    "text_top_margin": 0.045,
    "text_max_per_burst_gallery": 3,
    "text_max_per_burst_alternatives": 2,
    "text_query_template": "zdjęcie przedstawiające {query}",
    "lexical_bonus": 0.06,
    "category_mismatch_penalty": 0.12,
    "same_moment_window_minutes": 60,
    "same_moment_geo_radius_m": 3000.0,
    "same_moment_max_results": 36,
    "similar_geo_boost_weight": 0.025,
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
        except Exception:
            # Invalid local YAML must not disable the lexical fallback.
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
    for key, default, minimum, maximum in (
        ("same_moment_window_minutes", 60, 5, 360),
        ("same_moment_max_results", 36, 1, 200),
    ):
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
            values[key] = default
    radius = values.get("same_moment_geo_radius_m")
    try:
        radius_number = float(radius) if not isinstance(radius, bool) and isinstance(radius, (int, float)) else math.nan
    except (OverflowError, TypeError, ValueError):
        radius_number = math.nan
    if not math.isfinite(radius_number) or not 100.0 <= radius_number <= 50000.0:
        values["same_moment_geo_radius_m"] = 3000.0
    else:
        values["same_moment_geo_radius_m"] = radius_number
    for key, default in (
        ("duplicate_threshold", 0.94),
        ("image_min_similarity", 0.77),
        ("image_top_margin", 0.065),
        ("text_min_similarity", 0.088),
        ("text_top_margin", 0.045),
        ("lexical_bonus", 0.06),
        ("category_mismatch_penalty", 0.12),
        ("similar_geo_boost_weight", 0.025),
    ):
        value = values.get(key)
        try:
            number = float(value) if not isinstance(value, bool) and isinstance(value, (int, float)) else math.nan
        except (OverflowError, TypeError, ValueError):
            number = math.nan
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            values[key] = default
        else:
            values[key] = number
    for key, default in (
        ("text_max_per_burst_gallery", 3),
        ("text_max_per_burst_alternatives", 2),
    ):
        value = values.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            values[key] = default
    template = values.get("text_query_template")
    if not isinstance(template, str) or len(template) > 500 or (template.strip() and "{query}" not in template):
        values["text_query_template"] = DEFAULT_CONFIG["text_query_template"]
    else:
        values["text_query_template"] = template.strip()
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


def _select_model_files(files: Sequence[str], quantization: str = "q8") -> dict[str, str]:
    """Select only a CPU-friendly image/text ONNX pair and minimal tokenizer assets."""
    safe_files = [
        str(PurePosixPath(name)) for name in files
        if isinstance(name, str) and not PurePosixPath(name).is_absolute()
        and ".." not in PurePosixPath(name).parts
    ]
    onnx = [name for name in safe_files if name.casefold().endswith(".onnx")]
    cpu_markers = ("quantized", "int8", "uint8", "q8")
    forbidden_markers = ("fp16", "float16", "q4f16", "bnb4", "4bit")

    def is_forbidden(name: str) -> bool:
        lower = name.casefold().replace("-", "_")
        return any(marker in lower for marker in forbidden_markers)

    def is_cpu_quantized(name: str) -> bool:
        lower = name.casefold().replace("-", "_")
        return any(marker in lower for marker in cpu_markers)

    def encoder(kind: str) -> str | None:
        primary = "vision_model" if kind == "vision" else "text_model"
        alternatives = (primary, "image_model" if kind == "vision" else "language_model")
        candidates = [
            name for name in onnx
            if any(alias in PurePosixPath(name).name.casefold() for alias in alternatives)
            and not is_forbidden(name)
        ]
        if not candidates:
            return None
        quantized = [name for name in candidates if is_cpu_quantized(name)]
        pool = quantized or candidates
        def rank(name: str) -> tuple[int, int, int, str]:
            lower = name.casefold()
            marker_rank = next((index for index, marker in enumerate(cpu_markers) if marker in lower), len(cpu_markers))
            # Prefer the standard canonical graph if no supported quantized
            # variant is available; ignore q4/fp16/bnb4 for CPU inference.
            standard_rank = 0 if PurePosixPath(name).name.casefold() == f"{primary}.onnx" else 1
            return marker_rank, standard_rank, len(name), name
        return min(pool, key=rank)

    selected: dict[str, str] = {}
    required_assets = ("tokenizer.json", "tokenizer_config.json", "preprocessor_config.json", "config.json")
    for required in required_assets:
        matches = [name for name in safe_files if PurePosixPath(name).name.casefold() == required]
        if matches:
            selected[required] = min(matches, key=lambda name: (name.count("/"), len(name), name))
    vision_file, text_file = encoder("vision"), encoder("text")
    if vision_file:
        selected["vision_model"] = vision_file
    if text_file:
        selected["text_model"] = text_file
    missing = [name for name in (*required_assets, "vision_model", "text_model") if name not in selected]
    if missing:
        raise VisionIndexError("Repozytorium nie zawiera tokenizer_config/tokenizer/preprocessor/config oraz enkoderów ONNX vision/text.")
    for key in ("vision_model", "text_model"):
        model_path = PurePosixPath(selected[key])
        stem = model_path.name[:-5]
        companions = [
            name for name in safe_files
            if name.casefold().endswith(".onnx_data")
            and PurePosixPath(name).parent == model_path.parent
            and (PurePosixPath(name).name.casefold().startswith(stem.casefold()) or len([
                candidate for candidate in safe_files
                if candidate.casefold().endswith(".onnx_data") and PurePosixPath(candidate).parent == model_path.parent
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
        marker_path = directory / "model_ready.json"
        if marker_path.is_symlink() or not marker_path.is_file():
            return None
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
        sizes = {name: (directory / name).stat().st_size for name in selected.values()}
    except (OSError, UnicodeError, json.JSONDecodeError, VisionIndexError):
        return None
    expected = {
        "schema_version": "vision-model-ready-v1",
        "repository": config["repository"],
        "revision": config["revision"],
        "quantization": config["quantization"],
        "files": selected,
        "sizes": sizes,
    }
    for name in selected.values():
        path = directory / name
        if path.is_symlink() or not path.is_file():
            return None
    return selected if marker == expected else None


def model_id_for(directory: Path, *, config: dict[str, Any] | None = None) -> str:
    cfg = config or load_vision_config()
    files = _local_model_files(directory, cfg)
    if files is None:
        raise VisionIndexError("Lokalny model ONNX nie jest kompletny.")
    return f"{cfg['repository']}@{cfg['revision']}|quant={cfg['quantization']}|{files['vision_model']}|{files['text_model']}"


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
    config = load_vision_config(config_path)
    repository = str(config["repository"])
    directory = model_dir_for(repository, repository_root=repository_root)
    if _local_model_files(directory, config) is not None:
        return directory
    _assert_real_directory(models_root(repository_root), create=True)
    _assert_real_directory(directory, create=True)
    marker_path = directory / "model_ready.json"
    if marker_path.is_symlink():
        raise VisionIndexError("Znacznik gotowości modelu nie może być linkiem symbolicznym.")
    marker_path.unlink(missing_ok=True)
    if os.environ.get("HF_HUB_OFFLINE", "").strip().casefold() in {"1", "true", "yes", "on"}:
        raise VisionIndexError("HF_HUB_OFFLINE jest aktywne, a pełny model ONNX nie jest dostępny lokalnie; pobieranie pominięto.")
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except ImportError as exc:
        raise VisionIndexError('Brakuje pakietu huggingface-hub. Zainstaluj `pip install -e ".[vision]"`.') from exc
    try:
        files = list_repo_files(repository, revision=str(config["revision"]), token=token)
        selected = _select_model_files(files, str(config["quantization"]))
    except Exception as exc:
        raise VisionIndexError(f"Nie można odczytać listy plików repozytorium modelu (sprawdź połączenie/HF_HUB_OFFLINE): {exc}") from exc
    file_names = list(dict.fromkeys(selected.values()))
    total = len(file_names)
    total_bytes = 0
    sizes: dict[str, int] = {}
    for index, name in enumerate(file_names, start=1):
        target = directory.joinpath(*PurePosixPath(name).parts)
        current = directory
        for part in PurePosixPath(name).parts[:-1]:
            current = current / part
            _assert_real_directory(current, create=True)
        if target.is_symlink():
            raise VisionIndexError(f"Plik modelu nie może być linkiem symbolicznym: {target}")
        try:
            source = Path(hf_hub_download(repository, name, revision=str(config["revision"]), token=token))
            fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".download", dir=target.parent)
            copied = 0
            try:
                with os.fdopen(fd, "wb") as output, source.open("rb") as input_file:
                    while chunk := input_file.read(1024 * 1024):
                        output.write(chunk)
                        copied += len(chunk)
                os.replace(temp_name, target)
            finally:
                Path(temp_name).unlink(missing_ok=True)
        except Exception as exc:
            raise VisionIndexError(f"Nie udało się pobrać {name}: {exc}") from exc
        size = target.stat().st_size
        if size != copied:
            raise VisionIndexError(f"Rozmiar pobranego pliku {name} jest niespójny.")
        sizes[name] = size
        total_bytes += size
        if progress_callback:
            progress_callback(index, total, f"Model {index}/{total}: {PurePosixPath(name).name} · {size:,} B; łącznie zapisano {total_bytes:,} B")
    if set(sizes) != set(file_names):
        raise VisionIndexError("Pobrany model jest niekompletny.")
    marker = {
        "schema_version": "vision-model-ready-v1",
        "repository": config["repository"],
        "revision": config["revision"],
        "quantization": config["quantization"],
        "files": selected,
        "sizes": sizes,
    }
    fd, temp_name = tempfile.mkstemp(prefix=".model_ready.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(marker, handle, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, marker_path)
    finally:
        Path(temp_name).unlink(missing_ok=True)
    if _local_model_files(directory, config) is None:
        marker_path.unlink(missing_ok=True)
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


def _cached_onnx_session(directory: Path, model_id: str, kind: str, model_file: str) -> Any:
    key = (str(directory.resolve()), model_id, kind)
    with _SESSION_CACHE_LOCK:
        cached = _SESSION_CACHE.get(key)
        if cached is not None:
            return cached
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise VisionIndexError('Brakuje onnxruntime. Zainstaluj `pip install -e ".[vision]"`.') from exc
        session = ort.InferenceSession(str(directory / model_file), providers=["CPUExecutionProvider"])
        _SESSION_CACHE[key] = session
        return session


class OnnxVisionEmbedder:
    """Lazy CPU ONNX embedder; image and text sessions load independently."""

    def __init__(self, model_directory: str | os.PathLike[str], *, config: dict[str, Any] | None = None):
        self.directory = Path(model_directory)
        if self.directory.is_symlink():
            raise VisionIndexError("Katalog modelu nie może być linkiem symbolicznym.")
        self.config = config or load_vision_config()
        files = _local_model_files(self.directory, self.config)
        if files is None:
            raise VisionIndexError("Lokalny model ONNX nie jest kompletny.")
        self.files = files
        self.model_id = model_id_for(self.directory, config=self.config)
        self.preprocessor = _read_json_file(self.directory / files["preprocessor_config.json"])
        self.tokenizer_config = _read_json_file(self.directory / files["tokenizer_config.json"])
        self.model_config = _read_json_file(self.directory / files["config.json"])
        self.image_size = self._image_size()
        self.image_mean = self._channel_values(self.preprocessor.get("image_mean"), (0.5, 0.5, 0.5))
        self.image_std = self._channel_values(self.preprocessor.get("image_std"), (0.5, 0.5, 0.5))
        self.max_length = self._max_length()
        self.pad_token_id, self.pad_token = self._special_token("pad_token", "pad_token_id", ("<pad>", "[PAD]"), 0)
        self.eos_token_id, self.eos_token = self._special_token("eos_token", "eos_token_id", ("</s>", "<eos>"), None)
        self._tokenizer: Any | None = None
        self.np = _numpy()

    def _session(self, kind: str) -> Any:
        key = "vision_model" if kind == "vision" else "text_model"
        return _cached_onnx_session(self.directory, self.model_id, kind, self.files[key])

    def _get_tokenizer(self) -> Any:
        if self._tokenizer is None:
            try:
                from tokenizers import Tokenizer
            except ImportError as exc:
                raise VisionIndexError('Brakuje tokenizers. Zainstaluj `pip install -e ".[vision]"`.') from exc
            self._tokenizer = Tokenizer.from_file(str(self.directory / self.files["tokenizer.json"]))
        return self._tokenizer

    def _special_token(self, token_key: str, id_key: str, fallback_names: tuple[str, ...], fallback_id: int | None) -> tuple[int | None, str | None]:
        raw = self.tokenizer_config.get(token_key)
        if isinstance(raw, dict):
            token = raw.get("content")
        else:
            token = raw if isinstance(raw, str) else None
        token_id = self.tokenizer_config.get(id_key)
        if isinstance(token_id, bool) or not isinstance(token_id, int):
            token_id = None
        if token is None:
            token = next((name for name in fallback_names if name), None)
        if token_id is None and token:
            # Resolve the ID lazily only when text encoding is requested.
            return None, token
        return (token_id if token_id is not None else fallback_id), token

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
            self.tokenizer_config.get("model_max_length"),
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
        session = self._session("vision")
        inputs, outputs = session.get_inputs(), session.get_outputs()
        input_info = next((item for item in inputs if "pixel" in item.name.casefold() or "image" in item.name.casefold()), inputs[0])
        output_index = _output_index(outputs, ("image_embeds", "pooler_output", "image_embedding", "embeddings"))
        result = session.run([outputs[output_index].name], {input_info.name: tensor})[0]
        return _normalize_rows(result)

    def encode_text(self, texts: Sequence[str]) -> Any:
        np = self.np
        tokenizer = self._get_tokenizer()
        template = self.config.get("text_query_template", DEFAULT_CONFIG["text_query_template"])
        prefixes = ("zdjęcie", "zdjecie", "na zdjęciu", "na zdjeciu", "a photo")
        lowered = []
        for text in texts:
            query = str(text).strip().lower()  # Keep UTF-8 Polish diacritics intact.
            if isinstance(template, str) and template.strip() and not query.startswith(prefixes):
                query = template.replace("{query}", query)
            lowered.append(query)
        tokenizer.enable_truncation(max_length=self.max_length)
        encodings = tokenizer.encode_batch(lowered)
        pad_id = self.pad_token_id
        if pad_id is None and self.pad_token:
            pad_id = tokenizer.token_to_id(self.pad_token)
        if pad_id is None:
            pad_id = 0
        eos_id = self.eos_token_id
        if eos_id is None and self.eos_token:
            eos_id = tokenizer.token_to_id(self.eos_token)
        if eos_id is None:
            raise VisionIndexError("tokenizer_config.json nie zawiera rozpoznawalnego EOS token/id.")
        rows: list[list[int]] = []
        masks_list: list[list[int]] = []
        for encoding in encodings:
            # tokenizer.json may append EOS via a post-processor. Canonicalize
            # each row so EOS appears exactly once, at the end of text tokens.
            tokens = [int(token) for token in encoding.ids if int(token) != eos_id]
            tokens = tokens[: max(0, self.max_length - 1)] + [eos_id]
            attention = [1] * len(tokens)
            padding = self.max_length - len(tokens)
            rows.append(tokens + [pad_id] * padding)
            masks_list.append(attention + [0] * padding)
        ids = np.asarray(rows, dtype=np.int64).reshape((-1, self.max_length))
        masks = np.asarray(masks_list, dtype=np.int64).reshape((-1, self.max_length))
        session = self._session("text")
        inputs, outputs = session.get_inputs(), session.get_outputs()
        values: dict[str, Any] = {}
        for item in inputs:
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
        output_index = _output_index(outputs, ("text_embeds", "pooler_output", "text_embedding", "embeddings"))
        result = session.run([outputs[output_index].name], values)[0]
        return _normalize_rows(result)


def create_embedder(config_path: str | os.PathLike[str] | None = None, *, repository_root: str | os.PathLike[str] | None = None) -> OnnxVisionEmbedder:
    config = load_vision_config(config_path)
    directory = model_dir_for(str(config["repository"]), repository_root=repository_root)
    if _local_model_files(directory, config) is None:
        raise VisionIndexError("Lokalny model wizualny nie został pobrany.")
    return OnnxVisionEmbedder(directory, config=config)


_INDEX_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_INDEX_CACHE_LOCK = threading.Lock()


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
            fingerprints = np.asarray(archive["fingerprints"]).astype(str) if "fingerprints" in archive.files else np.asarray([], dtype=str)
        if schema != INDEX_SCHEMA or (model_id is not None and stored_model != model_id) or len(photo_ids) != len(vectors):
            return None
        if len(set(photo_ids.tolist())) != len(photo_ids):
            return None
        if len(fingerprints) not in (0, len(photo_ids)):
            return None
        return {"schema_version": schema, "model_id": stored_model, "photo_ids": photo_ids, "vectors": vectors, "fingerprints": fingerprints}
    except (OSError, ValueError, KeyError, EOFError):
        return None


def load_cached_embedding_index(project_id: str, path: str | os.PathLike[str], *, model_id: str | None = None) -> dict[str, Any] | None:
    """Cache decoded private vectors by project ID and file stat signature."""
    target = Path(path)
    if target.is_symlink():
        return None
    try:
        stat = target.stat()
    except OSError:
        return None
    key = (str(project_id), int(stat.st_mtime_ns), int(stat.st_size))
    with _INDEX_CACHE_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached is not None and (model_id is None or cached.get("model_id") == model_id):
            return cached
    decoded = load_embedding_index(target, model_id=model_id)
    if decoded is None:
        return None
    with _INDEX_CACHE_LOCK:
        _INDEX_CACHE[key] = decoded
        while len(_INDEX_CACHE) > 32:
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
    return decoded


def embedding_map(index: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(index, dict):
        return {}
    return {str(photo_id): vector for photo_id, vector in zip(index.get("photo_ids", []), index.get("vectors", []))}


def _fingerprint(path: Path, *, extra: str = "") -> str:
    try:
        stat = path.stat()
        material = f"{stat.st_size}:{stat.st_mtime_ns}:{extra}"
    except OSError:
        material = f"missing:{extra}"
    return hashlib.sha256(material.encode("utf-8", "replace")).hexdigest()


def save_embedding_index(path: str | os.PathLike[str], model_id: str, values: dict[str, Any], fingerprints: dict[str, str] | None = None) -> Path:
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
            np.savez_compressed(
                handle,
                schema_version=np.asarray(INDEX_SCHEMA, dtype=str),
                model_id=np.asarray(model_id, dtype=str),
                photo_ids=np.asarray(photo_ids, dtype=str),
                vectors=vectors.astype(np.float16),
                fingerprints=np.asarray([(fingerprints or {}).get(photo_id, "") for photo_id in photo_ids], dtype=str),
            )
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def _preview_is_valid(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        from PIL import Image
    except ImportError:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as decoded:
            decoded.load()
        return True
    except (OSError, ValueError, Image.DecompressionBombError):
        return False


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
    previous = load_embedding_index(target)
    same_model = previous is not None and previous.get("model_id") == model_id
    old_map = embedding_map(previous) if same_model else {}
    manifest_photos = [
        photo for photo in photos
        if isinstance(photo, dict)
        and isinstance(photo.get("photo_id"), str)
        and re.fullmatch(r"[0-9a-f]{12}", photo["photo_id"])
        and photo.get("media_type", "photo") in {"photo", "video"}
    ]
    previews = folder / "previews"
    source_root_value = manifest.get("source_root") if isinstance(manifest, dict) else None
    source_root = Path(source_root_value).expanduser() if isinstance(source_root_value, str) and source_root_value else None
    ffmpeg = shutil.which("ffmpeg")
    valid_photos: list[dict[str, Any]] = []
    fingerprints: dict[str, str] = {}
    media_paths: dict[str, Path | None] = {}
    for photo in manifest_photos:
        photo_id = photo["photo_id"]
        thumb = previews / f"{photo_id}.jpg"
        is_video = photo.get("media_type") == "video"
        original: Path | None = None
        if source_root is not None and isinstance(photo.get("relative_path"), str):
            try:
                rel = PurePosixPath(photo["relative_path"].replace("\\", "/"))
                candidate = source_root.joinpath(*rel.parts)
                resolved_root, resolved = source_root.resolve(strict=True), candidate.resolve(strict=True)
                if not rel.is_absolute() and not any(part in {"", ".", ".."} for part in rel.parts) and resolved.is_file() and resolved.is_relative_to(resolved_root) and not any(part.is_symlink() for part in (candidate, *candidate.parents) if part != resolved_root.parent):
                    original = resolved
            except (OSError, ValueError, RuntimeError):
                original = None
        if is_video:
            usable = original is not None or _preview_is_valid(thumb)
            media_paths[photo_id] = original
            fingerprint = _fingerprint(original, extra=f"video:{photo.get('duration_s')}:{_fingerprint(thumb)}") if original else _fingerprint(thumb, extra=f"video:{photo.get('duration_s')}:fallback")
        else:
            usable = _preview_is_valid(thumb)
            media_paths[photo_id] = thumb
            fingerprint = _fingerprint(thumb, extra="photo")
        if usable:
            valid_photos.append(photo)
            fingerprints[photo_id] = fingerprint
        elif progress_callback:
            progress_callback(0, max(1, len(manifest_photos)), f"Ostrzeżenie: pomijam niedostępny podgląd lub klip {photo_id}.")
    current_ids = {photo["photo_id"] for photo in valid_photos}
    old_fingerprints = {str(pid): str(value) for pid, value in zip(previous.get("photo_ids", []), previous.get("fingerprints", []))} if same_model and previous is not None else {}
    values = {photo_id: vector for photo_id, vector in old_map.items() if photo_id in current_ids and old_fingerprints.get(photo_id) == fingerprints.get(photo_id)}
    previous_ids = set(values)
    pending = [photo for photo in valid_photos if photo["photo_id"] not in values]
    changed = not same_model or len(values) != len(old_map) or len(old_fingerprints) != len(old_map)
    total = len(pending)
    batch_size = int(load_vision_config(config_path).get("batch_size", 16))
    done = 0
    from .video_frames import extract_video_keyframes
    for start in range(0, total, batch_size):
        batch = pending[start:start + batch_size]
        image_paths: list[Path] = []
        available: list[str] = []
        frame_temp = tempfile.TemporaryDirectory(prefix="photo-inventory-index-")
        try:
            frame_root = Path(frame_temp.name)
            for photo in batch:
                photo_id = photo["photo_id"]
                if photo.get("media_type") != "video":
                    image_paths.append(previews / f"{photo_id}.jpg")
                    available.append(photo_id)
                    continue
                fallback = previews / f"{photo_id}.jpg"
                frames, warning = extract_video_keyframes(
                    media_paths.get(photo_id), float(photo.get("duration_s") or 0), ffmpeg,
                    fallback_thumb_path=fallback,
                )
                if warning and progress_callback:
                    progress_callback(done, total, warning)
                if not frames:
                    continue
                paths = []
                try:
                    for frame_index, frame in enumerate(frames):
                        frame_path = frame_root / f"{photo_id}-{frame_index}.jpg"
                        frame.save(frame_path, format="JPEG", quality=92)
                        paths.append(frame_path)
                    vectors = _normalize_rows(embedder.encode_images(paths))
                    if len(vectors) != len(paths):
                        raise VisionIndexError("Liczba wektorów klatek nie zgadza się z liczbą klatek.")
                    # Normalize the mean so each clip contributes one unit vector;
                    # never embed a contact sheet in the ONNX/SigLIP path.
                    vector = _normalize_rows(np.mean(vectors, axis=0, keepdims=True))[0]
                    values[photo_id] = vector
                    available.append(photo_id)
                finally:
                    for frame in frames:
                        frame.close()
            # Encode photos together; clip vectors were aggregated frame by frame above.
            photo_paths = [path for path in image_paths if path.is_file()]
            if photo_paths:
                photo_ids = [path.stem for path in photo_paths]
                vectors = _normalize_rows(embedder.encode_images(photo_paths))
                if len(vectors) != len(photo_paths):
                    raise VisionIndexError("Liczba wektorów nie zgadza się z liczbą podglądów.")
                for photo_id, vector in zip(photo_ids, vectors):
                    values[photo_id] = vector
                    available.append(photo_id)
            done += len(set(available))
            save_embedding_index(target, model_id, values, fingerprints)
            changed = True
            if progress_callback:
                progress_callback(done, total, f"Indeksowanie wizualne: {done}/{total}")
        finally:
            frame_temp.cleanup()
    if changed or not target.is_file():
        save_embedding_index(target, model_id, values, fingerprints)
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
