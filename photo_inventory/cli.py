from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import run_inventory


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-inventory",
        description="Read-only inwentaryzacja zdjęć z lokalnego folderu.",
    )
    parser.add_argument("--source", required=True, help="Lokalny folder źródłowy ze zdjęciami.")
    parser.add_argument("--trip-id", required=True, help="Identyfikator/nazwa podróży; nie jest używany jako ścieżka źródłowa.")
    parser.add_argument("--output", required=True, help="Folder raportów, bezwzględnie poza folderem źródłowym.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report, json_path, html_path = run_inventory(args.source, args.trip_id, args.output)
    except (OSError, ValueError) as exc:
        print(f"Błąd: {exc}", file=sys.stderr)
        return 2

    summary = report["summary"]
    print("Inwentaryzacja zakończona (źródło tylko do odczytu).")
    print(f"Pliki: {summary['files_found']} | odczytane: {summary['files_read_ok']} | błędy: {summary['files_with_errors']}")
    print(f"Wymagają uwagi: {summary['attention_files']} | błędy listowania: {summary['directory_read_errors']}")
    print(f"JSON: {Path(json_path)}")
    print(f"HTML: {Path(html_path)}")
    return 0
