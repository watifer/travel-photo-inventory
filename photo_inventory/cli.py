from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import run_inventory
from .candidates import run_candidates


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-inventory",
        description="Read-only inwentaryzacja zdjęć z lokalnego folderu.",
        epilog="Interaktywna lokalna galeria: python -m photo_inventory gallery --source FOLDER --trip-id ID",
    )
    parser.add_argument("--source", required=True, help="Lokalny folder źródłowy ze zdjęciami.")
    parser.add_argument("--trip-id", required=True, help="Identyfikator/nazwa podróży; nie jest używany jako ścieżka źródłowa.")
    parser.add_argument("--output", required=True, help="Folder raportów, bezwzględnie poza folderem źródłowym.")
    return parser


def build_gallery_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-inventory gallery",
        description="Uruchamia lokalną, interaktywną galerię ze strefami czasu i GPS.",
    )
    parser.add_argument("--source", required=True, help="Lokalny folder źródłowy ze zdjęciami (tylko odczyt).")
    parser.add_argument("--trip-id", required=True, help="Własny identyfikator projektu; nie musi być nazwą folderu.")
    parser.add_argument(
        "--state-dir",
        help="Katalog lokalnego stanu i miniatur; domyślnie ignorowane przez Git data/local_gallery/ w repozytorium.",
    )
    parser.add_argument("--zone-radius-m", type=int, help="Początkowy promień stref w metrach (100–1000; domyślnie 400).")
    parser.add_argument("--hotel-radius-m", type=int, help="Początkowy promień filtra od strefy (100–5000; domyślnie 500).")
    parser.add_argument("--visit-gap-minutes", type=int, help="Przerwa rozpoczynająca nowy blok wizyty (15–240; domyślnie 60).")
    parser.add_argument("--port", type=int, default=0, help="Port lokalny; 0 wybiera wolny port.")
    parser.add_argument("--no-browser", action="store_true", help="Nie otwieraj automatycznie przeglądarki.")
    return parser


def _gallery_main(argv: list[str]) -> int:
    args = build_gallery_parser().parse_args(argv)
    try:
        from .gallery import GalleryStore
        from .gallery_web import run_gallery_server

        state_dir = Path(args.state_dir).expanduser() if args.state_dir else Path(__file__).resolve().parents[1] / "data" / "local_gallery"
        print("Skan galerii odczytuje metadane i tworzy miniatury tylko na żądanie.")
        print("Jeśli źródło jest w Google Drive w trybie strumieniowania, odczyt może pobrać pliki — użyj folderu dostępnego offline.")
        store = GalleryStore(
            args.source,
            args.trip_id,
            state_dir,
            zone_radius_m=args.zone_radius_m,
            hotel_radius_m=args.hotel_radius_m,
            visit_gap_minutes=args.visit_gap_minutes,
        )
        summary = store.payload()["summary"]
        print(
            f"Indeks gotowy: {summary['photo_count']} zdjęć, {summary['gps_count']} z poprawnym GPS, "
            f"{summary['zone_count']} stref, {summary['visit_count']} bloków wizyt."
        )
        run_gallery_server(store, port=args.port, open_browser=not args.no_browser)
        return 0
    except (OSError, ValueError) as exc:
        print(f"Błąd galerii: {exc}", file=sys.stderr)
        return 2


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "gallery":
        return _gallery_main(arguments[1:])
    if arguments and arguments[0] == "candidates":
        parser = argparse.ArgumentParser(
            prog="photo-inventory candidates",
            description="Tworzy lokalny raport HTML i CSV do ręcznej selekcji zdjęć.",
        )
        parser.add_argument("--source", required=True, help="Lokalny folder źródłowy ze zdjęciami.")
        parser.add_argument(
            "--output",
            required=True,
            help="Folder wynikowy poza folderem źródłowym i poza repozytorium Git.",
        )
        parser.add_argument("--name", default="photo_candidates", help="Bazowa nazwa plików CSV/HTML.")
        args = parser.parse_args(arguments[1:])
        try:
            csv_path, html_path = run_candidates(args.source, args.output, args.name)
        except (OSError, ValueError) as exc:
            print(f"Błąd: {exc}", file=sys.stderr)
            return 2
        print("Raport kandydatów gotowy; oryginały pozostają tylko do odczytu.")
        print(f"CSV: {csv_path}")
        print(f"HTML: {html_path}")
        return 0

    args = build_parser().parse_args(arguments)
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
