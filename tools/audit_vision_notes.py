#!/usr/bin/env python3
"""Read-only audit of saved Vision notes; this tool never calls an API.

STRONG entries are included in WEAK; the two marker counts overlap and must
not be added. A zero STRONG count is not proof that notes are clean: detection
is heuristic. Near-duplicate Jaccard uses every Unicode alphanumeric token,
with no minimum-length filter; 0.60 is a reporting convention, not a tuned
empirical threshold.

Moment labels follow ``build_moments`` defaults (60-minute moment gap,
90-second burst gap). For dated photos, a burst is a chain of chronologically
adjacent photos whose consecutive gaps are each at most 90 seconds; a larger
gap starts a new burst, so a singleton is a burst. A chain's total span can
exceed 90 seconds. Undated photos are grouped by parent folder and each such
folder-group becomes one burst; that is not evidence of temporal proximity.
Thus two dated photos 400 seconds apart with no intervening photos can be in
the same moment but separate bursts.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from photo_inventory.ai.vision_audit import (  # noqa: E402
    AuditReadError,
    audit_projects_root,
    audit_summary,
    audit_vision_notes,
)


_COLUMNS = (
    ("project", "project"),
    ("entries", "entries"),
    ("video", "video_entries"),
    ("STRONG(photo)", "strong"),
    ("WEAK(photo; incl. STRONG)", "weak"),
    ("exact", "exact"),
    ("near", "near"),
    ("same_burst", "same_burst"),
    ("same_moment", "same_moment"),
    ("different", "different"),
    ("unknown", "unknown"),
    ("unmatched", "unmatched"),
    ("status", "status"),
)


def _configure_utf8_streams() -> None:
    """Keep Polish report output safe when stdout uses a legacy Windows code page."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _value(row: dict[str, Any], field: str) -> str:
    if field in {"same_burst", "same_moment", "different", "unknown"}:
        return str(row.get("pair_classes", {}).get(field, 0))
    return str(row.get(field, ""))


def _print_table(rows: list[dict[str, Any]]) -> None:
    headers = [column[0] for column in _COLUMNS]
    cells = [[_value(row, field) for _label, field in _COLUMNS] for row in rows]
    widths = [max(len(headers[index]), *(len(row[index]) for row in cells)) if cells else len(headers[index]) for index in range(len(headers))]
    print(" | ".join(headers[index].ljust(widths[index]) for index in range(len(headers))))
    print("-+-".join("-" * width for width in widths))
    for row in cells:
        print(" | ".join(row[index].ljust(widths[index]) for index in range(len(headers))))


def _print_project_report(report: dict[str, Any]) -> None:
    summary = audit_summary(report)
    print(f"Projekt: {report['project']} | status: {report['status']} | moments: {summary['moments_status']}")
    print(
        f"Wpisy dopasowane: {summary['entries']} (video: {summary['video_entries']}); "
        f"STRONG na zdjęciach: {summary['strong']}; WEAK na zdjęciach: {summary['weak']}; "
        f"exact: {summary['exact']}; near: {summary['near']}; unmatched: {summary['unmatched']}"
    )
    print("Uwaga: WEAK zawiera STRONG — liczników nie sumuj; 0 STRONG nie dowodzi czystości opisów.")
    if report["strong_entries"]:
        print("STRONG:")
        for item in report["strong_entries"]:
            print(
                f"  {item['photo_id']} | relative_path={item.get('relative_path') or 'n/d'}; "
                f"media_type={item.get('media_type') or 'n/d'}; taken_at={item.get('taken_at') or 'n/d'}: "
                f"{item['vision_notes']}"
            )
    if report["weak_entries"]:
        print("WEAK (raport-only; zawiera także wpisy STRONG):")
        for item in report["weak_entries"]:
            print(
                f"  {item['photo_id']} | relative_path={item.get('relative_path') or 'n/d'}; "
                f"media_type={item.get('media_type') or 'n/d'}; taken_at={item.get('taken_at') or 'n/d'}: "
                f"{item['vision_notes']}"
            )
    if report["unmatched_entries"]:
        print("Wpisy bez dopasowania w manifest.json (poza licznikami STRONG/WEAK):")
        for item in report["unmatched_entries"]:
            label = item["photo_id"] if item["photo_id"] is not None else f"<brak photo_id; wpis {item['index']}>"
            print(f"  {label}: {item['vision_notes']}")
    for label, key in (("exact", "exact_pairs"), ("near", "near_pairs")):
        if report[key]:
            print(f"Pary {label}:")
            for item in report[key]:
                left, right = item["photo_ids"]
                for detail in item["photo_details"]:
                    print(
                        f"  {detail['photo_id']} | relative_path={detail.get('relative_path') or 'n/d'}; "
                        f"media_type={detail.get('media_type') or 'n/d'}; "
                        f"taken_at={detail.get('taken_at') or 'n/d'}; "
                        f"moment_id={detail.get('moment_id') or 'n/d'}; "
                        f"burst_id={detail.get('burst_id') or 'n/d'}"
                    )
                jaccard = item.get("jaccard")
                jaccard_text = f"{jaccard:.3f}" if isinstance(jaccard, (int, float)) and not isinstance(jaccard, bool) else "n/d"
                delta = item.get("time_delta_s", "n/d")
                delta_text = f"{delta:g}" if isinstance(delta, (int, float)) and not isinstance(delta, bool) else "n/d"
                print(
                    f"  {left} ↔ {right}: {item['relation']}; "
                    f"Jaccard={jaccard_text}; time_delta_s={delta_text}"
                )
    if not report["strong_entries"] and not report["weak_entries"] and not report["unmatched_entries"] and not report["exact_pairs"] and not report["near_pairs"]:
        print("Nie znaleziono markerów ani duplikatów.")


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    parser = argparse.ArgumentParser(description="Read-only audyt vision_notes.json bez wywołań API.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--project-dir", type=Path, help="katalog jednego projektu")
    group.add_argument("--projects-root", type=Path, help="katalog zawierający projekty jako bezpośrednie podkatalogi")
    args = parser.parse_args(argv)

    if args.project_dir is not None:
        try:
            report = audit_vision_notes(args.project_dir)
        except AuditReadError as exc:
            print(f"Błąd odczytu audytu: {exc}.", file=sys.stderr)
            return 1
        _print_project_report(report)
        return 0

    try:
        rows = audit_projects_root(args.projects_root)
    except AuditReadError as exc:
        print(f"Błąd odczytu audytu: {exc}.", file=sys.stderr)
        return 1
    _print_table(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
