#!/usr/bin/env python3
"""Read-only local evaluation of storyboard caption-style heuristics."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from photo_inventory.ai.style_metrics import (
    METRIC_NAMES,
    caption_stems,
    compute_style_metrics,
    vision_notes_stem_overlap_average,
)

# ``METRIC_NAMES`` are always recomputed from scenes by compute_style_metrics;
# this also backfills new heuristics when evaluating older saved storyboards.
EVALUATOR_METRIC_NAMES = (*METRIC_NAMES, "vision_notes_stem_overlap_average")


def _configure_utf8_streams() -> None:
    """Keep Polish labels and paths usable on Windows legacy code pages."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _parse_label(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise ValueError("--label musi mieć format NAME=PATH.")
    name, raw_path = value.split("=", 1)
    name, raw_path = name.strip(), raw_path.strip()
    if not name or not raw_path:
        raise ValueError("--label wymaga niepustej nazwy i ścieżki w formacie NAME=PATH.")
    return name, Path(raw_path).expanduser()


def _storyboard_path(project_path: Path) -> Path:
    if project_path.is_dir():
        return project_path / "storyboard.json"
    if project_path.name == "storyboard.json":
        return project_path
    raise ValueError(f"Nie znaleziono katalogu projektu ani pliku storyboard.json: {project_path}")


def _read_storyboard(project_path: Path) -> tuple[dict[str, Any], Path]:
    path = _storyboard_path(project_path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Nie można odczytać storyboard.json ({type(exc).__name__}): {path}") from exc
    if not isinstance(document, dict) or not isinstance(document.get("scenes"), list):
        raise ValueError(f"Storyboard musi zawierać listę scenes: {path}")
    return document, path


def _read_vision_notes_by_photo_id(storyboard_path: Path) -> dict[str, str]:
    """Read sibling vision_notes.json when usable; optional notes never block evaluation."""
    notes_path = storyboard_path.parent / "vision_notes.json"
    try:
        document = json.loads(notes_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    records = document.get("photos") if isinstance(document, dict) else None
    if not isinstance(records, list):
        return {}
    by_photo_id: dict[str, str] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        photo_id, notes = item.get("photo_id"), item.get("vision_notes")
        if isinstance(photo_id, str) and photo_id and isinstance(notes, str):
            by_photo_id.setdefault(photo_id, notes)
    return by_photo_id


def evaluate_labels(label_specs: list[str]) -> dict[str, Any]:
    """Compute each project's metrics afresh, then average repeated labels."""
    projects: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, int | float | None]]] = defaultdict(list)
    for raw_spec in label_specs:
        label, project_path = _parse_label(raw_spec)
        storyboard, source_path = _read_storyboard(project_path)
        metrics: dict[str, int | float | None] = compute_style_metrics(storyboard)
        metrics["vision_notes_stem_overlap_average"] = vision_notes_stem_overlap_average(
            storyboard,
            _read_vision_notes_by_photo_id(source_path),
            stemmer=caption_stems,
        )
        projects.append({
            "label": label,
            "storyboard": str(source_path),
            "metrics": metrics,
        })
        grouped[label].append(metrics)

    averages: dict[str, Any] = {}
    for label, samples in grouped.items():
        metric_averages: dict[str, int | float | None] = {}
        for key in EVALUATOR_METRIC_NAMES:
            values = [sample[key] for sample in samples if sample[key] is not None]
            metric_averages[key] = sum(values) / len(values) if values else None
        averages[label] = {"project_count": len(samples), "metrics": metric_averages}
    return {"projects": projects, "group_averages": averages}


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(
        description="Recompute read-only Polish storyboard style metrics from scenes."
    )
    parser.add_argument(
        "--label", action="append", required=True, metavar="NAME=PATH",
        help="project directory (or storyboard.json); repeat to compare projects and average matching labels",
    )
    args = parser.parse_args(argv)
    try:
        report = evaluate_labels(args.label)
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"Błąd ewaluacji storyboardu: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
