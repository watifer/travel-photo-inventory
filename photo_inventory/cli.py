from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import run_inventory
from .candidates import run_candidates


def _configure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photo-inventory",
        description="Read-only inwentaryzacja zdjęć z lokalnego folderu oraz niezależne polecenia projektu.",
        epilog=(
            "Galeria: python -m photo_inventory gallery --source FOLDER --trip-id ID\n"
            "Nowy skan: python -m photo_inventory scan --source FOLDER --project-id ID\n"
            "Dry-run AI: python -m photo_inventory ai describe --project-id ID\n"
            "Render MP4: python -m photo_inventory render --project-id ID --dry-run"
        ),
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


def _scan_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="photo-inventory scan",
        description="Skanuje lokalne JPG/PNG oraz opcjonalnie HEIC i tworzy prywatny manifest z podglądami.",
    )
    parser.add_argument("--source", required=True, help="Lokalny folder źródłowy ze zdjęciami (tylko odczyt).")
    parser.add_argument("--project-id", required=True, help="Bezpieczny identyfikator nowego projektu historii.")
    parser.add_argument("--project-dir", help="Prywatny katalog wynikowy; domyślnie ignorowane przez Git data/story_projects/<id>/.")
    parser.add_argument("--gallery-state", help="Opcjonalny lokalny gallery_state.json do pobrania etykiet miejsc.")
    parser.add_argument("--moment-gap-minutes", type=int, default=60, help="Przerwa dzieląca epizody czasowe (5–360 min; domyślnie 60).")
    args = parser.parse_args(argv)
    try:
        from .project_scan import scan_project

        manifest = scan_project(
            args.source,
            args.project_id,
            project_dir=args.project_dir,
            gallery_state_path=args.gallery_state,
            moment_gap_minutes=args.moment_gap_minutes,
        )
    except (OSError, ValueError) as exc:
        print(f"Błąd skanowania projektu: {exc}", file=sys.stderr)
        return 2

    summary = manifest["summary"]
    output_dir = Path(args.project_dir).expanduser() if args.project_dir else Path(__file__).resolve().parents[1] / "data" / "story_projects" / manifest["project_id"]
    print("Skan projektu zakończony; oryginalne zdjęcia pozostają tylko do odczytu.")
    print(
        f"Zdjęcia: {summary['photo_count']} | gotowe podglądy: {summary['preview_ready_count']} | "
        f"błędy podglądu: {summary['failed_preview_count']} | epizody: {summary.get('moment_count', 0)}"
    )
    print(f"Manifest: {output_dir / 'manifest.json'}")
    print(f"Epizody i alternatywne kadry: {output_dir / 'moments.json'}")
    if summary["unsupported_heic_count"]:
        print(
            f"Uwaga: HEIC/HEIF bez podglądu: {summary['unsupported_heic_count']}; wymaga opcjonalnego pillow-heif. "
            "Zainstaluj `python -m pip install -e \".[heif]\"` i uruchom skan ponownie."
        )
    for warning in manifest.get("warnings", []):
        print(f"Uwaga: {warning}")
    return 0


def _ai_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog="photo-inventory ai",
        description="Dwuetapowy potok Gemini. Domyślnie tylko dry-run; do każdego wywołania generującego wymagane jest --execute.",
    )
    parser.add_argument("--list-models", action="store_true", help="Jawnie pobiera modele dostępne dla GEMINI_API_KEY.")
    actions = parser.add_subparsers(dest="action")

    describe = actions.add_parser("describe", help="Etap A: krótkie opisy zdjęć w partiach 10–15.")
    describe.add_argument("--project-id", required=True)
    describe.add_argument("--project-dir", help="Katalog wyników skanu; domyślnie data/story_projects/<id>/.")
    describe.add_argument("--config", help="Lokalny plik YAML modelu/ustawień; domyślnie config.yaml.")
    describe.add_argument("--max-vision-photos", type=int, help="Limit zdjęć wysyłanych do Vision AI; 0 wyłącza limit (domyślnie 150).")
    describe.add_argument("--execute", action="store_true", help="Jawnie zezwala na wywołania Gemini API.")

    concepts = actions.add_parser("concepts", help="Etap B1: koncepcje filmu i pytania pomocnicze.")
    concepts.add_argument("--project-id", required=True)
    concepts.add_argument("--project-dir", help="Katalog wyników skanu; domyślnie data/story_projects/<id>/.")
    concepts.add_argument("--config", help="Lokalny plik YAML modelu/ustawień; domyślnie config.yaml.")
    concepts.add_argument("--facts", help="Opcjonalny plik zwykłych notatek lub faktów z [F1].")
    concepts.add_argument("--answers", help="Odpowiedzi na pytania pomocnicze jako ścieżka do pliku lub krótki tekst.")
    concepts.add_argument("--ordering", choices=("auto", "chronological", "thematic", "person"), default="auto")
    concepts.add_argument("--focus-person", help="Opcjonalny opis bohatera dla układu person.")
    concepts.add_argument("--narrator", choices=("auto", "we", "i", "impersonal"), default="auto", help="Spójny podmiot narracji (domyślnie auto).")
    concepts.add_argument("--participants", help="Osoby z pola ‘Kto był’ do wyboru narracji auto.")
    concepts.add_argument("--execute", action="store_true", help="Jawnie zezwala na wywołanie Gemini API.")
    concepts.add_argument("--force", action="store_true", help="Pozwala zastąpić istniejące story_concepts.json.")

    storyboard = actions.add_parser("storyboard", help="Etap B2: scenariusz właściwy i poprawki.")
    storyboard.add_argument("--project-id", required=True)
    storyboard.add_argument("--project-dir", help="Katalog wyników skanu; domyślnie data/story_projects/<id>/.")
    storyboard.add_argument("--config", help="Lokalny plik YAML modelu/ustawień; domyślnie config.yaml.")
    storyboard.add_argument("--facts", help="Opcjonalny plik prywatnych notatek/faktów; bez niego notatki są puste.")
    storyboard.add_argument("--topic", help="Opcjonalne nadpisanie tematu z fakty.md.")
    storyboard.add_argument("--tone", help="Opcjonalne nadpisanie tonu z fakty.md.")
    storyboard.add_argument("--min-scenes", type=int, help="Minimalna liczba scen (nadpisuje min_scenes z config.yaml).")
    storyboard.add_argument("--max-scenes", type=int, help="Maksymalna liczba scen (1–65; nadpisuje max_scenes z config.yaml).")
    storyboard.add_argument("--concept", type=int, choices=(1, 2, 3), help="Koncepcja z story_concepts.json.")
    storyboard.add_argument("--answers", help="Odpowiedzi jako ścieżka do pliku lub krótki tekst.")
    storyboard.add_argument("--feedback", help="Zwykły feedback do istniejącego storyboardu.")
    storyboard.add_argument("--pace", choices=("spokojne", "naturalne", "dynamiczne"), help="Tempo filmu (domyślnie z config.yaml lub naturalne).")
    storyboard.add_argument("--ordering", choices=("auto", "chronological", "thematic", "person"), default=None)
    storyboard.add_argument("--focus-person", help="Opcjonalny opis bohatera dla układu person.")
    storyboard.add_argument("--narrator", choices=("auto", "we", "i", "impersonal"), default=None, help="Spójny podmiot narracji; --feedback domyślnie zachowuje poprzedni wybór.")
    storyboard.add_argument("--participants", help="Osoby z pola ‘Kto był’ do wyboru narracji auto.")
    storyboard.add_argument("--execute", action="store_true", help="Jawnie zezwala na wywołanie Gemini API.")
    storyboard.add_argument("--force", action="store_true", help="Jawnie zezwala zastąpić istniejący storyboard.json.")
    storyboard.add_argument("--no-visual-review", action="store_true", help="Pomiń drugi, multimodalny przegląd miniatur w tym uruchomieniu.")

    args = parser.parse_args(argv)
    if args.list_models:
        if args.action is not None:
            parser.error("--list-models nie łączy się z akcją describe ani storyboard.")
        try:
            from .ai.pipeline import run_list_models

            run_list_models()
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Błąd AI: {exc}", file=sys.stderr)
            return 2
        return 0

    if args.action is None:
        parser.print_help(sys.stderr)
        return 2

    try:
        from .ai.pipeline import run_concepts, run_describe, run_storyboard

        if args.action == "describe":
            run_describe(
                args.project_id,
                config_path=args.config,
                project_dir=args.project_dir,
                max_vision_photos=args.max_vision_photos,
                execute=args.execute,
            )
        elif args.action == "concepts":
            run_concepts(
                args.project_id,
                facts_path=args.facts,
                config_path=args.config,
                project_dir=args.project_dir,
                ordering_mode=args.ordering,
                focus_person=args.focus_person,
                narrator_mode=args.narrator,
                participants=args.participants,
                answers=args.answers,
                execute=args.execute,
                force=args.force,
            )
        else:
            run_storyboard(
                args.project_id,
                topic=args.topic,
                tone=args.tone,
                facts_path=args.facts,
                config_path=args.config,
                project_dir=args.project_dir,
                min_scenes=args.min_scenes,
                max_scenes=args.max_scenes,
                concept=args.concept,
                answers=args.answers,
                feedback=args.feedback,
                pace=args.pace,
                ordering_mode=args.ordering,
                focus_person=args.focus_person,
                narrator_mode=args.narrator,
                participants=args.participants,
                execute=args.execute,
                force=args.force,
                no_visual_review=args.no_visual_review,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Błąd AI: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    _configure_utf8_streams()
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "creator":
        from .creator_web import creator_main

        return creator_main(arguments[1:])
    if arguments and arguments[0] == "render":
        from .render import render_main

        return render_main(arguments[1:])
    if arguments and arguments[0] == "gallery":
        return _gallery_main(arguments[1:])
    if arguments and arguments[0] == "scan":
        return _scan_main(arguments[1:])
    if arguments and arguments[0] == "ai":
        return _ai_main(arguments[1:])
    if arguments and arguments[0] == "vision":
        parser = argparse.ArgumentParser(prog="photo-inventory vision", description="Opcjonalny indeks zdjęć ONNX działający lokalnie.")
        parser.add_argument("action", choices=("status", "download", "index"))
        parser.add_argument("--project-dir", help="Bezpośrednia ścieżka do katalogu prywatnego projektu.")
        parser.add_argument("--project-id", help="ID projektu w data/story_projects/<project_id>.")
        parser.add_argument("--config", help="Ścieżka do config.yaml.")
        args = parser.parse_args(arguments[1:])
        try:
            from .vision_index import build_project_index, download_vision_model, model_status
            if args.action == "status":
                import json
                print(json.dumps(model_status(args.config), ensure_ascii=False, indent=2))
            elif args.action == "download":
                path = download_vision_model(args.config, progress_callback=lambda done, total, message: print(message))
                print(f"Model ONNX gotowy: {path}")
            else:
                if args.project_id and args.project_dir:
                    parser.error("vision index przyjmuje --project-id albo --project-dir, nie oba naraz")
                if not args.project_id and not args.project_dir:
                    parser.error("vision index wymaga --project-id albo --project-dir")
                if args.project_id:
                    from .project_scan import project_dir_for, safe_project_id
                    project_dir = project_dir_for(safe_project_id(args.project_id))
                else:
                    project_dir = Path(args.project_dir)
                import json
                result = build_project_index(project_dir, config_path=args.config, progress_callback=lambda done, total, message: print(message))
                print(json.dumps(result, ensure_ascii=False, indent=2))
        except (OSError, ValueError, RuntimeError) as exc:
            print(f"Błąd indeksu wizualnego: {exc}", file=sys.stderr)
            return 2
        return 0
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
