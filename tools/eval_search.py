#!/usr/bin/env python3
"""Read-only local evaluation of photo-text search against one project."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

def _configure_utf8_streams() -> None:
    """Keep Polish CLI output usable on Windows consoles with legacy code pages."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


DEFAULT_CASES = [
    {"query": query}
    for query in (
        "wielbłąd",
        "morze",
        "zachód słońca",
        "góry",
        "kawa",
        "samochód terenowy",
    )
]


def _read_json(path: Path, default: Any) -> Any:
    if path.is_symlink() or not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Nie można odczytać JSON {path}: {exc}") from exc


def _notes_by_id(folder: Path, photo_ids: set[str]) -> tuple[dict[str, str], int]:
    document = _read_json(folder / "vision_notes.json", {})
    items = document.get("photos", []) if isinstance(document, dict) else []
    notes: dict[str, str] = {}
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            photo_id, text = item.get("photo_id"), item.get("vision_notes")
            if photo_id in photo_ids and isinstance(text, str) and text.strip():
                notes.setdefault(photo_id, text[:600])
    return notes, len(notes)


def _coverage(folder: Path, photos: list[dict[str, Any]], moments: dict[str, Any]) -> dict[str, int]:
    ids = {str(photo.get("photo_id")) for photo in photos if isinstance(photo.get("photo_id"), str)}
    notes, direct_count = _notes_by_id(folder, ids)
    inherited = dict(notes)
    for episode in moments.get("episodes", []):
        if not isinstance(episode, dict):
            continue
        for burst in episode.get("bursts", []):
            if not isinstance(burst, dict):
                continue
            burst_ids = [pid for pid in burst.get("photo_ids", []) if pid in ids]
            representative = next((notes[pid] for pid in burst_ids if pid in notes), "")
            if representative:
                for photo_id in burst_ids:
                    inherited.setdefault(photo_id, representative)
    described_photos = sum(
        1 for photo in photos
        if photo.get("media_type", "photo") != "video" and photo.get("photo_id") in inherited
    )
    return {
        "photos": sum(1 for p in photos if p.get("media_type", "photo") != "video"),
        "videos": sum(1 for p in photos if p.get("media_type") == "video"),
        "direct_notes": direct_count,
        "photos_with_notes_after_burst_inheritance": described_photos,
    }


def _expected_ids(case: dict[str, Any], photos: list[dict[str, Any]]) -> set[str]:
    expected_ids = case.get("expected_ids", [])
    expected_paths = case.get("expected_path_contains", [])
    if not isinstance(expected_ids, list) or any(not isinstance(x, str) for x in expected_ids):
        raise ValueError("expected_ids musi być listą tekstowych photo_id.")
    if not isinstance(expected_paths, list) or any(not isinstance(x, str) for x in expected_paths):
        raise ValueError("expected_path_contains musi być listą tekstowych podciągów.")
    ids = set(expected_ids)
    return {
        str(photo["photo_id"])
        for photo in photos
        if isinstance(photo.get("photo_id"), str)
        and (
            photo["photo_id"] in ids
            or any(part in str(photo.get("relative_path") or "") for part in expected_paths)
        )
    }


def calculate_metrics(
    returned: list[dict[str, Any]], expected_project_ids: set[str], top_k: int
) -> dict[str, float]:
    """Calculate case metrics, deduplicating expected hits by photo ID."""
    top = returned[:top_k]
    top_hits = len({str(item.get("photo_id")) for item in top} & expected_project_ids)
    all_hits = len({str(item.get("photo_id")) for item in returned} & expected_project_ids)
    denominator = len(expected_project_ids)
    precision_denominator = min(top_k, len(returned))
    return {
        "precision_at_k": top_hits / precision_denominator if precision_denominator else 0.0,
        "recall_at_k": top_hits / denominator if denominator else 0.0,
        "recall_all": all_hits / denominator if denominator else 0.0,
    }


def _filter_moments(moments: dict[str, Any], allowed_ids: set[str]) -> dict[str, Any]:
    """Keep the existing episode/burst structure but remove other media IDs."""
    result = dict(moments)
    episodes = []
    for episode in moments.get("episodes", []):
        if not isinstance(episode, dict):
            continue
        copy = dict(episode)
        if isinstance(copy.get("photo_ids"), list):
            copy["photo_ids"] = [pid for pid in copy["photo_ids"] if pid in allowed_ids]
        if isinstance(copy.get("bursts"), list):
            copy["bursts"] = [
                {**burst, "photo_ids": [pid for pid in burst.get("photo_ids", []) if pid in allowed_ids]}
                for burst in copy["bursts"] if isinstance(burst, dict)
            ]
        if isinstance(copy.get("alternatives"), dict):
            copy["alternatives"] = {
                base: [pid for pid in ids if pid in allowed_ids]
                for base, ids in copy["alternatives"].items() if base in allowed_ids
            }
        episodes.append(copy)
    result["episodes"] = episodes
    return result


def _load_cases(path: Path | None) -> list[dict[str, Any]]:
    cases = DEFAULT_CASES if path is None else _read_json(path, None)
    if not isinstance(cases, list) or any(not isinstance(case, dict) for case in cases):
        raise ValueError("--cases musi zawierać listę obiektów JSON.")
    for case in cases:
        if not isinstance(case.get("query"), str) or not case["query"].strip():
            raise ValueError("Każdy przypadek wymaga niepustego pola query.")
        _expected_ids(case, [])
    return cases


def evaluate_project(
    project: Path,
    *,
    config_path: Path | None = None,
    cases_path: Path | None = None,
    top_k: int = 10,
    media_type: str = "all",
) -> tuple[dict[str, int], list[dict[str, Any]], str]:
    """Run the current ranker without writing to the project directory."""
    if top_k < 1:
        raise ValueError("--top-k musi być liczbą całkowitą >= 1.")
    if media_type not in {"all", "photo", "video"}:
        raise ValueError("--media-type musi mieć wartość all, photo albo video.")
    folder = project.expanduser().resolve(strict=True)
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("--project musi wskazywać katalog projektu.")
    manifest = _read_json(folder / "manifest.json", None)
    if not isinstance(manifest, dict) or not isinstance(manifest.get("photos"), list):
        raise ValueError("Projekt nie ma prawidłowego manifest.json.")
    all_photos = [p for p in manifest["photos"] if isinstance(p, dict) and isinstance(p.get("photo_id"), str)]
    moments = _read_json(folder / "moments.json", {"episodes": []})
    if not isinstance(moments, dict):
        moments = {"episodes": []}
    coverage = _coverage(folder, all_photos, moments)
    selected = [
        p for p in all_photos
        if media_type == "all" or p.get("media_type", "photo") == media_type
    ]
    by_id = {p["photo_id"]: p for p in selected}
    filtered_moments = _filter_moments(moments, set(by_id))
    cases = _load_cases(cases_path)

    # Import lazily so input/coverage validation remains usable without vision extras.
    from photo_inventory.vision_index import (
        create_embedder, embedding_map, load_cached_embedding_index,
        load_vision_config, model_status,
    )
    from photo_inventory.creator_alternatives import rank_alternatives

    repo_root = Path(__file__).resolve().parents[1]
    config = load_vision_config(config_path)
    status = model_status(config_path, repository_root=repo_root)
    embeddings: dict[str, Any] = {}
    embedder = None
    mode = "Lokalny fallback leksykalny · ONNX niedostępny"
    if status.get("ready"):
        index = load_cached_embedding_index(
            folder.name, folder / "embeddings.npz", model_id=status.get("model_id")
        )
        embeddings = {
            photo_id: vector for photo_id, vector in embedding_map(index).items()
            if photo_id in by_id
        }
        if embeddings:
            try:
                embedder = create_embedder(config_path, repository_root=repo_root)
                mode = "ONNX · tekst→obraz"
            except (ImportError, OSError, ValueError, RuntimeError):
                embeddings, embedder = {}, None
    if not embeddings:
        mode = "Lokalny fallback leksykalny · brak indeksu ONNX"

    output: list[dict[str, Any]] = []
    for case in cases:
        query = case["query"].strip()
        query_embedding = embedder.encode_text([query])[0] if embedder is not None else None
        result = rank_alternatives(
            folder.name,
            "eval-search-base",
            folder,
            by_id,
            filtered_moments,
            query,
            embeddings=embeddings,
            query_embedding=query_embedding,
            vision_config=config,
            result_limit=24,
            media_type=media_type,
            max_per_burst=config.get("text_max_per_burst_gallery", 3),
        )
        returned = result.get("similar", [])
        source_counts = Counter(
            str(card.get("match_source") or result.get("matching_mode") or "unknown")
            for card in returned
        )
        expected = _expected_ids(case, selected)
        top = returned[:top_k]
        entry: dict[str, Any] = {
            "query": query,
            "matching_mode": result.get("matching_mode", mode),
            "count": len(returned),
            "match_sources": dict(source_counts),
            "top": [
                {
                    "relative_path": str(by_id.get(card.get("photo_id"), {}).get("relative_path", "")),
                    "similarity": card.get("similarity"),
                    "match_source": card.get("match_source") or result.get("matching_mode") or "unknown",
                }
                for card in top
            ],
        }
        if "expected_ids" in case or "expected_path_contains" in case:
            metrics = calculate_metrics(returned, expected, top_k)
            entry["expected_in_project"] = len(expected)
            entry["metrics"] = metrics
        output.append(entry)
    return coverage, output, mode


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path, help="Katalog lokalnego projektu ze skanem zdjęć")
    parser.add_argument("--config", type=Path, help="Opcjonalny lokalny config.yaml")
    parser.add_argument("--cases", type=Path, help="Plik JSON z przypadkami query/expected_*")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--media-type", choices=("all", "photo", "video"), default="all")
    args = parser.parse_args(argv)
    try:
        coverage, reports, mode = evaluate_project(
            args.project,
            config_path=args.config,
            cases_path=args.cases,
            top_k=args.top_k,
            media_type=args.media_type,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Błąd ewaluacji: {exc}", file=sys.stderr)
        return 2
    print(f"Pokrycie: {json.dumps(coverage, ensure_ascii=False, sort_keys=True)}")
    print(f"Tryb ogólny: {mode}")
    for report in reports:
        print(f"\nZapytanie: {report['query']}")
        print(f"  matching_mode={report['matching_mode']} wyniki={report['count']} źródła={report['match_sources']}")
        for index, item in enumerate(report["top"], start=1):
            print(f"  {index:>2}. {item['relative_path']} | similarity={item['similarity']} | match_source={item['match_source']}")
        if "metrics" in report:
            metrics = report["metrics"]
            print(
                f"  expected_in_project={report['expected_in_project']} "
                f"P@K={metrics['precision_at_k']:.3f} "
                f"Recall@K={metrics['recall_at_k']:.3f} "
                f"Recall(all)={metrics['recall_all']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
