# Inwentaryzacja zdjęć podróżnych — etap 1

Minimalny, lokalny moduł CLI do **read-only** spisu plików zdjęciowych. Polecenia inwentaryzacji i ręcznej selekcji nie wykonują cullingu, oceniania jakości ani analizy twarzy. Niezależny, jawnie uruchamiany potok historii z Gemini opisano w osobnej sekcji na końcu tego dokumentu.

## Wymagania i instalacja (Windows)

- Python 3.11 lub nowszy; projekt jest przeznaczony do uruchomienia również na **Pythonie 3.14**.
- Pillow jest jedyną zależnością wymaganą do formatów JPG/JPEG, PNG, TIFF, WebP, AVIF, BMP i GIF.
- HEIC/HEIF wymaga dodatkowego, opcjonalnego `pillow-heif`; na Windows dla Pythona 3.14 dostępne są koła x64/ARM64, ale nie należy zakładać gotowego koła dla 32-bitowego Pythona.

W PowerShell, z katalogu projektu:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Aby włączyć HEIC/HEIF:

```powershell
python -m pip install -r requirements-heif.txt
```

Alternatywnie po instalacji projektu można użyć `python -m pip install -e ".[heif]"` zamiast `requirements-heif.txt`.

## Uruchomienie

Podaj **lokalną ścieżkę** do folderu ze zdjęciami, dowolny identyfikator podróży i oddzielny folder raportów. Nazwa folderu podróży nie jest zakodowana w programie i może się zmieniać.

```powershell
python -m photo_inventory `
  --source "D:\Google Drive\folder-podrozy" `
  --trip-id "2026-jesien" `
  --output "D:\PhotoReports"
```

Wartości powyżej są przykładem — ścieżki i identyfikator należy podać dla danego uruchomienia. Folder wyjściowy równy folderowi źródłowemu lub znajdujący się wewnątrz niego jest odrzucany. Wyjście nie jest tworzone ani zapisywane w źródle. Raporty o tej samej nazwie w folderze wyjściowym są przy kolejnym uruchomieniu atomowo zastępowane; źródło pozostaje nietknięte.

Pełny zestaw testów (syntetyczne obrazy w katalogach tymczasowych; bez prywatnych zdjęć i bez prawdziwych żądań API) wymaga także dodatków AI:

```powershell
python -m pip install -r requirements-ai.txt
python -m unittest discover -s tests -v
```

## Kreator filmów w przeglądarce (Windows)

Aby zacząć bez wpisywania poleceń, uruchom `Uruchom_Kreator.bat` w katalogu projektu. Wymaga środowiska `.venv` z dodatkami AI i renderowania; jeśli go brakuje, skrypt pokaże gotowe polecenia instalacji. Możesz też uruchomić `python -m photo_inventory creator` — domyślnie Kreator nasłuchuje wyłącznie na `127.0.0.1:8765` i otwiera przeglądarkę. `--port 0` wybiera wolny port, a `--no-browser` wyłącza automatyczne otwarcie.

### Opcjonalne lokalne podobieństwo zdjęć (ONNX)

Lokalny indeks obraz+tekst jest opcjonalny i nie korzysta z PyTorch, Transformers ani zewnętrznych API. Zainstaluj go osobno przez `python -m pip install -e ".[vision]"` (albo `python -m pip install -r requirements-vision.txt`). Samo uruchomienie programu nie pobiera modelu. Pobieranie jest jawne: sprawdź `python -m photo_inventory vision status`, a następnie uruchom `python -m photo_inventory vision download` lub użyj przycisku w Ustawieniach Kreatora. Indeks projektu utworzysz poleceniem `python -m photo_inventory vision index --project-dir data/story_projects/ID` albo w panelu alternatyw zdjęć. Wektory pozostają w prywatnym `embeddings.npz`; bez dodatków lub modelu Kreator zachowuje dotychczasowe wyszukiwanie leksykalne.

W interfejsie wybierz folder zdjęć, długość i styl historii, popraw scenariusz, a następnie wygeneruj MP4. Zdjęcia źródłowe i muzyka są tylko do odczytu. Dane projektu, miniatury, scenariusz, ustawienia napisów oraz MP4 pozostają w `data/story_projects/<project_id>/`; lokalny klucz Gemini zapisuje się w ignorowanym `data/creator_secrets.json` (lub może pochodzić z `GEMINI_API_KEY` / `.env`). Klucz nie jest wyświetlany ponownie ani zapisywany w logach. Modele można ustawić w panelu Ustawienia. Błąd 429 oznacza limit zapytań na minutę albo dzienny limit konta; odczekaj lub wybierz model o dostępniejszym limicie, w tym osobny model do opisu zdjęć.

## Lokalna galeria GEO i czasu

Interaktywny przegląd 800 (lub innej liczby) zdjęć uruchomisz poleceniem z katalogu projektu:

```powershell
python -m photo_inventory gallery `
  --source "D:\ścieżka\do\lokalnie\dostępnych\zdjęć" `
  --trip-id "oman-2026"
```

`--trip-id` jest własnym identyfikatorem projektu, nie nazwą ani stałą ścieżką folderu. Galeria otwiera się w przeglądarce, a serwer nasłuchuje wyłącznie na `127.0.0.1`. Nie używa zewnętrznych map, fontów, bibliotek JavaScript ani API. Zakończ działanie serwera przez `Ctrl+C`.

Galeria tworzy prywatny stan i miniatury w ignorowanym przez Git `data/local_gallery/<trip-id>/`. Lokalny JSON zawiera między innymi GPS, daty EXIF, ścieżkę źródła, etykiety, decyzje i notatki; miniatury są pochodnymi bez EXIF. Przed zapisem program sprawdza, czy plik stanu, pliki tymczasowe i miniatury będą ignorowane przez Git; odmówi startu, jeśli katalog w repozytorium nie jest bezpieczny. Własny katalog można podać przez `--state-dir`; powinien leżeć poza repozytorium albo być ignorowany. Nie dodawaj lokalnych danych wymuszeniem do Git. Zdjęcia źródłowe są tylko do odczytu: galeria ich nie przenosi, nie usuwa ani nie zmienia. Oznaczenie `reject` jest odwracalną decyzją w lokalnym stanie, nie operacją na pliku.

Strefy są grupowane przestrzennie wzorem Haversine w standardowej bibliotece Pythona. Domyślny promień strefy to 400 m (zmieniany suwakiem); promień filtra odległości od wybranej strefy zaczyna się od 500 m. Grupowanie używa stałych punktów odniesienia, bez łańcuchowego scalania dalekich punktów. Ta sama lokalizacja może mieć osobne bloki wizyt w różnych porach i dniach, ale zachowuje wspólną strefę. Powracająca strefa otrzymuje wyłącznie sugestię możliwej bazy — nazwa, np. „Hotel”, jest ręczna.

Filtry obejmują dzień EXIF, strefę, decyzję i wyszukiwanie ścieżki; można też pokazać tylko wybraną strefę, ją ukryć albo ukryć zdjęcia w określonym promieniu od strefy odniesienia. Pliki bez poprawnego GPS lub daty pozostają widoczne w grupach „Bez GPS” / „Bez daty EXIF”; nie są po cichu odrzucane. Bloki bez GPS są grupowane według dnia i czasu, a w nagłówku bloku można nadać wspólną ręczną etykietę, np. nazwę wycieczki. Etykieta obejmuje zdjęcia z tego bloku i zapisuje się lokalnie; po zmianie grupowania różne odziedziczone etykiety są pokazywane jako konflikt do ręcznego rozstrzygnięcia. Dzień pochodzi z EXIF. Program nie wylicza strefy czasowej. Decyzje `keep`, `maybe`, `reject`, notatki oraz etykiety stref i bloków są zapisywane w tle lokalnie.

Odczyt metadanych wymaga dostępu do plików, a miniatury są tworzone dopiero podczas przewijania galerii. Jeżeli folder Google Drive jest w trybie strumieniowania, samo otwarcie zdjęcia może spowodować pobranie go przez dostawcę systemu. Do pilota używaj plików już dostępnych offline; program nie korzysta z API Google Drive.

## Wyniki i format

Dla identyfikatora `2026-jesien` powstają poza źródłem:

- `2026-jesien_inventory.json` — główny wynik; zawiera `trip_id`, ścieżkę źródłową, posortowaną listę zdjęć i podsumowanie.
- `2026-jesien_summary.html` — czytelny raport bez zewnętrznych skryptów, stylów, obrazów ani połączeń sieciowych.

Każdy rekord zdjęcia zawiera ścieżkę względną, nazwę, rozszerzenie, rozmiar, wykryty format, wymiary zapisane w pliku i wymiary wyświetlane po uwzględnieniu EXIF Orientation, orientację, datę EXIF wraz ze źródłowym tagiem i jawnie odczytanym offsetem strefy (jeśli istnieje), GPS w stopniach dziesiętnych, braki metadanych, status oraz błąd odczytu. Brak zapisuje się jako `null` i/lub status/źródło `"brak"`; program nie używa czasu systemowego ani nie wylicza strefy czasowej lub lokalizacji. GPS nie jest geokodowany.

Podsumowanie raportuje liczbę znalezionych i odczytanych plików, rozszerzenia i formaty, braki wymiarów/orientacji/daty/GPS, błędy odczytu oraz listę plików wymagających uwagi. „Wymaga uwagi” oznacza brak kluczowych metadanych albo błąd/ograniczenie odczytu — nie jest oceną jakości zdjęcia.

## Bezpieczeństwo i ograniczenia

- Program otwiera źródła wyłącznie do odczytu; niczego nie obraca, nie poprawia, nie przenosi ani nie usuwa. Nie wykonuje żądań sieciowych i nie wysyła plików ani metadanych do usług zewnętrznych. Katalogi/linki symboliczne nie są śledzone.
- Folder Google Drive musi być widoczny jako ścieżka lokalnego systemu plików (np. Google Drive for desktop). Program nie korzysta z API Google Drive. Przy trybie strumieniowania sam dostawca systemu może pobierać plik podczas odczytu; jeśli wymagany jest brak ruchu sieciowego, użyj lokalnie zsynchronizowanego i dostępnego offline folderu.
- Obsługiwane rozszerzenia w bazowej instalacji: JPG/JPEG/JPE/JFIF, PNG, TIFF, WebP, AVIF, BMP i GIF (AVIF zależy od obsługi w danym kole Pillow). HEIC/HEIF jest opcjonalne; bez `pillow-heif` takie pliki są jawnie raportowane jako ograniczenie, ale skan pozostałych formatów trwa dalej.
- Inwentaryzacja odczytuje nagłówek i metadane, nie renderuje ani nie zapisuje pikseli. Nie jest pełnym testem integralności każdego strumienia obrazu; uszkodzenie występujące dopiero przy pełnym dekodowaniu może nie zostać wykryte. W GIF raportowane są wymiary obrazu, a nie analiza wszystkich klatek. Formaty RAW (np. DNG/CR2/NEF) i pliki inne niż obrazki nie są inwentaryzowane.
- Orientacja „portrait/landscape/square” wynika z wymiarów po zastosowaniu EXIF Orientation logicznie w pamięci; oryginalne wymiary są zachowane w raporcie.

## Etap 2: raport kandydatów do ręcznej selekcji

Etap 2 jest osobnym, lokalnym przepływem. Nie zastępuje ani nie zmienia polecenia Etapu 1. Tworzy pliki poza źródłem i poza repozytorium Git — folder wyjściowy (oraz katalog miniatur, także po rozwiązaniu ścieżek i symlinków) równy źródłu, znajdujący się w nim albo wewnątrz repozytorium Git jest odrzucany niezależnie od wartości `--name` (chroni to przed przypadkowym dodaniem raportów, np. `trip-review.csv` / `trip-review.html`, do publicznego repozytorium). W PowerShell:

```powershell
python -m photo_inventory candidates `
  --source "D:\Photos\trip" `
  --output "D:\PhotoReports" `
  --name "trip-review"
```

`--name` jest opcjonalne i domyślnie wynosi `photo_candidates`; nie może być puste ani zawierać separatorów ścieżki, `:` lub znaku NUL. Powstają:

- `<name>.html` — samodzielny raport do przeglądania, z miniaturami w `<name>_thumbnails/`; HTML, CSS i obrazy są lokalne, bez skryptów, CDN ani żądań sieciowych.
- `<name>.csv` — kolejka ręcznej oceny. Kolumny: `photo_id`, `content_sha256`, `relative_path`, `file_name`, `date`, `decision`, `note`, `status`, `duplicate_group`, `schema_version` (stała wartość `candidates-v2`). Starsze 8-kolumnowe pliki CSV sprzed dodania ochrony formuł (bez `schema_version` i `duplicate_group`) są nadal jednoznacznie rozpoznawane i migrowane przy ponownym uruchomieniu bez modyfikacji ręcznych notatek. Nowe wiersze mają `decision=undecided`; dozwolone wartości to dokładnie `undecided`, `keep`, `reject`. `reject` jest tylko etykietą i nigdy nie usuwa, nie przenosi ani nie ukrywa oryginału.

### Identyfikatory, duplikaty i ponowne uruchomienie

`content_sha256` to SHA-256 bajtów oryginalnego pliku, liczony strumieniowo blokami 1 MiB. Wyłącznie identyczny hash oznacza dokładny duplikat; zawartość nie jest utożsamiana na podstawie nazwy, wymiarów ani podobieństwa. Aktywne (nie-`stale`) pliki o identycznym `content_sha256` otrzymują wspólną etykietę grupy w kolumnie `duplicate_group` (`dup-<prefiks SHA-256>`), sekcję zbiorczą „Dokładne duplikaty (identyczny SHA-256)” z linkami wewnętrznymi oraz wyraźne oznaczenie na kartach w HTML. Unikalne pliki oraz wpisy `stale` mają puste `duplicate_group`. Każda ścieżka ma oddzielny wiersz i osobny `photo_id`, a samo oznaczenie duplikatu nigdy nie ustawia automatycznie `keep` ani `reject`. `photo_id` to `ph-` plus SHA-256 UTF-8 znormalizowanej ścieżki względnej POSIX (separatory `/`, segmenty Unicode NFC), separatora NUL, oryginalnej ścieżki względnej POSIX jako rozróżniacza, separatora NUL i `content_sha256`. Oryginalna pisownia ścieżki jest zawsze uwzględniona, aby różne ścieżki normalizujące się do tego samego tekstu miały różne ID niezależnie od pozostałych plików w skanie. Identyczne bajty w różnych ścieżkach mają zatem różne klucze decyzji. ID jest stabilne dla tej samej ścieżki i treści; zmiana ścieżki lub treści tworzy nowe ID.

Przy kolejnym uruchomieniu decyzja i notatka są zachowywane wyłącznie dla tego samego `photo_id`. Nowe pliki dostają `undecided`. Dawne wiersze pozostają w CSV ze statusem `stale`, gdy plik zniknął albo zmieniła się ścieżka lub treść; decyzje nie są automatycznie przenoszone. Status `current` oznacza plik widoczny i możliwy do podglądu, a `preview_unavailable` — wykryty plik bez utworzonej miniatury. Każdy błąd listowania katalogu lub sprawdzenia typu wpisu (symlink/junction) podczas skanowania przerywa tworzenie lub aktualizację raportu z czytelnym komunikatem — niepewny wpis nie jest śledzony ani otwierany, niekompletny skan nie jest zapisywany, a istniejące CSV i HTML pozostają bez zmian. Błędny CSV, brak wymaganych kolumn, zduplikowane lub nieznane dodatkowe kolumny, niekompletny schemat `candidates-v2` (np. `schema_version` bez `duplicate_group` lub `duplicate_group` bez `schema_version`), nieobsługiwana wartość `schema_version`, powtórzone lub niebezpieczne ID albo decyzja spoza dozwolonego zbioru również przerywa uruchomienie przed zmianą istniejących plików CSV i HTML. Po edycji CSV można ponownie uruchomić polecenie, aby odświeżyć widok HTML.

### Bezpieczna edycja CSV w arkuszu kalkulacyjnym

Aby zapobiec wykonywaniu formuł przez programy arkuszowe (Excel, LibreOffice Calc, Google Sheets), wartości w polach tekstowych (`relative_path`, `file_name`, `date`, `note`) zaczynające się od `=`, `+`, `-`, `@`, tabulatora (`\t`), powrotu karetki (`\r`), albo od dowolnych wiodących białych znaków Unicode rozpoznawanych przez `str.isspace()` (np. spacja, `\t`, `\n`, `\r`, `\v`, `\f`, spacja nierozdzielająca `\u00a0`, `\u3000`) poprzedzających `=`, `+`, `-` lub `@` są w formacie `candidates-v2` poprzedzane odwracalnym apostrofem `'` (a apostrofy poprzedzające taki ciąg otrzymują dodatkowy `'`). Znaki nieuznawane przez Unicode za białe znaki (np. znak o zerowej szerokości `\u200b`) nie są traktowane jako białe znaki. Identyfikator `photo_id` jest zawsze liczony z prawdziwej ścieżki i nigdy nie jest modyfikowany.

Rozpoznawanie formatu jest jawne dzięki kolumnie `schema_version` (`candidates-v2`):
- **Starszy CSV (8 kolumn, bez `schema_version` i bez `duplicate_group`):** pola tekstowe są odczytywane dosłownie, bez zdejmowania wiodącego `'`. Przykładowo ręczna notatka `'=tekst` pozostaje dokładnie `'=tekst` w HTML, a przy zapisie do `candidates-v2` zostaje zabezpieczona jako `''=tekst`.
- **CSV `candidates-v2`:** przy ponownym uruchomieniu program zdejmuje pojedynczy apostrof ochronny, dzięki czemu HTML pokazuje oryginalną nazwę/notatkę, a kolejne zapisy CSV są idempotentne (nie dublują apostrofów). Przy ręcznej edycji pliku `candidates-v2` w czystym edytorze tekstu pojedynczy `'` przed takim ciągiem pełni rolę znaku ochronnego (dosłowne `'=tekst` zapisuje się jako `''=tekst`). Nie usuwaj ani nie zmieniaj wartości w kolumnie `schema_version`.

Zalecany import do arkusza: użyj opcji importu danych z tekstu/CSV z kodowaniem **UTF-8**, separatorem **przecinek (`,`)** i ustaw typ wszystkich kolumn jako **Tekst** (zapobiega to automatycznemu przeformatowaniu dat i zachowuje dokładne wartości). W komórce zabezpieczonej może być widoczny wiodący apostrof `'` — nie trzeba go usuwać; zarówno jego pozostawienie, jak i wpisanie nowej notatki zaczynającej się od `=`, `+`, `-` lub `@` zostanie poprawnie zachowane przy następnym uruchomieniu (a nowa wartość zostanie automatycznie zabezpieczona przy zapisie CSV).

### Metadane, flagi i prywatność Etapu 2

Data jest wyświetlana wyłącznie z dostępnego pola daty EXIF. Brak daty pozostaje brakiem; nie są używane daty systemowe, zgadywane strefy czasowe ani inne uzupełnienia. Czytelne flagi informują o braku daty, niedostępnym podglądzie, dokładnym duplikacie i nieaktualnym wierszu. To sygnały techniczne do przeglądu, nie ocena jakości. Etap 2 nie analizuje twarzy, zamkniętych oczu, podobieństwa kadrów ani ostrości.

W HTML i CSV nie ma GPS ani pól GPS; Etap 2 nie kopiuje surowego JSON Etapu 1, który może zawierać GPS. Wyniki zawierają ścieżki względne i nazwę pliku, nigdy pełną ścieżkę źródła. Miniatury zapisuje wyłącznie w folderze wyjściowym jako nowe pliki JPEG bez kopiowania metadanych EXIF. Oryginały są czytane, ale nie są modyfikowane. Etap 2 nie wykonuje żądań sieciowych i nie wysyła zdjęć ani metadanych. Jeśli folder jest dostawcą strumieniowego dysku chmurowego, sam system może pobierać dane przy odczycie; dla pełnego offline użyj lokalnie dostępnego źródła.

## Python 3.14 / Windows i CI

Projekt wymaga Pythona 3.11 lub nowszego i Pillow `>=12,<14`; `pillow-heif` pozostaje opcjonalny. Workflow `.github/workflows/tests.yml` instaluje projekt i uruchamia wszystkie testy na `windows-latest` z Pythonem 3.14. Jest to konfiguracja CI, a nie dowód wykonania na danym commicie: wynik Windows/Python 3.14 należy potwierdzić w GitHub Actions po uruchomieniu workflow. Lokalne testy opisuj zgodnie z faktycznym wynikiem i wersją Pythona użytego do ich uruchomienia. Testy tworzą wyłącznie syntetyczne obrazy w katalogach tymczasowych.

## Niezależny potok historii: scan → ai

Ten potok jest osobny od galerii GEO/czasu i od dotychczasowej inwentaryzacji. Nie wymaga GPS ani wcześniejszego ręcznego oznaczania zdjęć. Brak GPS nie oznacza hotelu ani mniejszej ważności zdjęcia. Galeria może być opcjonalnym źródłem ręcznych etykiet miejsc; nie jest wymagana.

### Instalacja i konfiguracja

Włącz dodatki AI (testy nigdy nie wykonują prawdziwych żądań):

```powershell
python -m pip install -r requirements-ai.txt
```

Alternatywnie: `python -m pip install -e ".[ai]"`. Do HEIC/HEIF doinstaluj także `python -m pip install -e ".[heif]"`. Bez `pillow-heif` skan pokaże czytelne ostrzeżenie i pominie podglądy HEIC/HEIF.

Skonfiguruj klucz Gemini lokalnie w ignorowanym przez Git `.env`:

```text
GEMINI_API_KEY=tu_wstaw_wlasny_klucz
```

Jeśli wartość jest zdefiniowana jednocześnie w lokalnym `.env` i w środowisku procesu, pierwszeństwo ma `.env`.

Najpierw wybierz model dostępny na swoim koncie; to jedyne polecenie, które jawnie pobiera listę z Gemini:

```powershell
python -m photo_inventory ai --list-models
```

Skopiuj `config.example.yaml` jako `config.yaml` i wklej dokładną nazwę wybranego modelu do `model`. Opcjonalne `vision_model` wybiera osobny model dla Etapu A; puste lub pominięte pole oznacza fallback do `model`, który nadal obsługuje Etapy B1/B2. Następnie opcjonalnie skopiuj `fakty.example.md` jako prywatny `fakty.md`; można też użyć zwykłych notatek lub nie podawać ich wcale. Ten plik, `config.yaml`, `.env` oraz `data/` są ignorowane przez Git. Nie wpisuj do notatek surowego GPS ani lokalnych ścieżek.

### Skan lokalny

```powershell
python -m photo_inventory scan `
  --source "D:\Photos\oman" `
  --project-id "oman-2026"
```

Skan rekurencyjnie obejmuje JPG/JPEG i PNG, a także HEIC/HEIF po doinstalowaniu dodatku; płaski folder jest pełnoprawnym i domyślnym układem. Tworzy `manifest.json` oraz `moments.json`: kadry są grupowane w epizody według EXIF (`--moment-gap-minutes`, domyślnie 60 min), a krótkie serie oznaczane jako bursty. Zdjęcia bez daty dostają jawny epizod `undated` (bez zgadywania dat), zwykle według folderu nadrzędnego. Struktura `moments.json` zawiera listy ujęć z epizodu i burstu oraz sąsiadów do przyszłego przeglądu alternatywnych kadrów. Manifest trzyma lokalne ścieżki względne, daty EXIF, wymiary, orientację i dokładny GPS **wyłącznie lokalnie**; podglądy są JPEG do 1024 px, po zastosowaniu orientacji EXIF i bez EXIF. `photo_id` to pierwsze 12 znaków SHA-256 pliku. Cache i wyniki są poza Git.

Dla klipów skan zapisuje `taken_at` oraz `taken_at_provenance`. Gdy `ffprobe` zwraca aware `creation_time`, instant jest zachowany do sekund, a offset wyświetlania pochodzi wyłącznie z jawnie strefowanych zdjęć z tego samego skanu: w oknie ±12 godzin wygrywa najczęstszy offset; przy remisie wygrywa offset zdjęcia najbliższego klipowi, a przy równym dystansie — leksykograficznie mniejszy napis offsetu. Jeśli w oknie nie ma zdjęć, wybierany jest najczęstszy offset projektu; remis rozstrzyga najwcześniejsze zdjęcie, a potem mniejszy napis offsetu. Bez jawnego dowodu stosowany jest UTC (`utc_fallback`). Kandydat pozostaje poza rekordem manifestu; proweniencja przechowuje `source`, `raw_value`, `resolution`, `applied_offset` i `evidence_photo_id`. `MANIFEST_SCHEMA` się nie zmienia; stare manifesty pozostają czytelne i nie są migrowane. Naive `creation_time`, ścienny czas z `com.apple.quicktime.creationdate` oraz host-local mtime zachowują dotychczasowe zachowanie i ograniczenia. Rekordy zachowane przez `preserve_missing_ids` nie są źródłem dowodu strefy ani nie są przez ten post-pass zmieniane.

Dla wideo z `taken_at_provenance` skan porównuje rozpoznany czas ścienny nazwy pliku — tylko gdy początek nazwy bez rozszerzenia ma format `YYYYMMDD_HHMMSS` (np. `20260601_101530.mp4`) — z wyświetlanym `taken_at`, bez konwersji strefy hosta. W proweniencji zapisuje podpisane `filename_delta_s` (czas nazwy minus `taken_at`) i `filename_check`: `ok` do `FILENAME_TIME_WARN_SECONDS = 1800` s włącznie, `warn` powyżej tego progu albo `n/d`, gdy jednej z dat nie da się odczytać. To ostrzeżenie nigdy nie zmienia `taken_at`; `n/d` nie zwiększa licznika ostrzeżeń. `manifest["warnings"]` dostaje jeden wiersz podsumowania wyłącznie przy co najmniej jednym `warn` lub `utc_fallback`; czysty skan nie dodaje takiego wiersza. Próg 1800 s wybrano jako ostrzegawczy margines po przeglądzie przez autora poza sandboxem rzeczywistych różnic do ok. 9,6 min (większość poniżej 3 min); dane te nie były mierzone ani odtwarzane w sandboxie.

### Ponowny skan: strefy czasowe i numeracja momentów

W jednym zmierzonym projekcie, na jednym hoście CET (+01:00), podczas ponownego skanu w grudniu 2026 r. `moments.json` zawierał 32 epizody przed i po poprawce strefy. Zbiory zdjęć były identyczne w 32/32 epizodach; zmienione ID `moment-NNN`: 0; zestawy tylko-przed i tylko-po: 0. Równe pozostały także `schema_version`, `moment_gap_minutes`, `burst_gap_seconds`, `photo_to_moment` oraz listy burstów we wszystkich 32 epizodach. Tekst pól `taken_at_start` i `taken_at_end` zmienił się w dwóch epizodach przy niezmienionym instancie UTC (delta 0 s): `moment-021` — początek i koniec `2026-12-02T16:35:04` → `2026-12-02T19:35:04+04:00` (Unix `1796225704`); `moment-028` — początek `2026-12-03T16:20:11` → `2026-12-03T19:20:11+04:00` (`1796311211`) i koniec `2026-12-03T16:22:47` → `2026-12-03T19:22:47+04:00` (`1796311367`). To pojedynczy pomiar, nie gwarancja dla innych projektów ani hostów.

**Wniosek z kodu, nie osobny pomiar:** na tym samym hoście CET stare naiwne czasy klipów były prawdopodobnie interpretowane przez `_taken_timestamp()` jako te same chwile UTC, więc `build_moments` najpewniej tworzył wcześniej te same epizody i bursty. Potwierdzone korzyści poprawki to poprawne, jawnie strefowane wartości ścienne w manifeście i tekście przekazywanym modelowi oraz sortowanie `describe` po tekstowym `taken_at`.

**Niezmierzone ryzyko:** ponowne odczytanie starego manifestu na hoście w innej strefie niż przy pierwotnym skanie lub w okolicy zmiany czasu może zmienić grupowanie i numery momentów. `story_concepts.json` i `storyboard.json` przechowują ID momentów; jeśli grupowanie faktycznie się zmieni, stare ID mogą wskazywać inne momenty bez błędu walidacji. Po rescanie nadal zalecamy ponownie wygenerować koncepcje i storyboard, ponieważ zmienione teksty `taken_at` trafiają do modelu i warto sprawdzić aktualne grupowanie — nie dlatego, że pomiar wykazał oczekiwaną renumerację.

**Odrębna zmiana puli Vision, nie renumeracja momentów:** w jednym projekcie i pojedynczym pomiarze historyczny przebieg `cli.py scan` → ówczesny mutujący dry-run zmienił pulę z 130 zdjęć + 20 klipów na 150 zdjęć + 0 klipów. `cli.py scan` wyzerował `vision_photo_ids`, a CLI `ai describe` nie udostępnia `include_videos`, więc ówczesny dry-run wyliczył i zapisał pulę bez klipów; przyczyna nie była związana z poprawką stref czasowych. W `vision_photo_ids` 88 poprzednich ID wypadło, a 88 nowych weszło do puli.

W tym samym pomiarze, osobno od zmiany puli, `alternatives` różniło się w 23 epizodach. Te różnice dotyczą selekcji i alternatyw, nie zbiorów zdjęć epizodów ani `moment-NNN`. Obecny dry-run nie zapisuje puli. `cli.py scan` nadal nie przekazuje zachowanej puli, w przeciwieństwie do ścieżki reskanu w `creator_web.py`; pusty `vision_photo_ids` powoduje w `_story_photo_pool()` fallback do zdjęć z manifestu, a nie błąd tej funkcji. Jeśli `vision_notes.json` nie zawiera opisów wszystkich zdjęć z fallbacku, `run_concepts` zgłosi jawny błąd o brakujących opisach i wskaże ponowne wykonanie etapu `describe`.

**Backlog — ograniczenia CLI (zweryfikowane w kodzie i pomocy):** `ai describe` nie udostępnia opcji `include_videos`, a `cli.py scan` nie przekazuje poprzedniego `vision_photo_ids` do `scan_project` (w odróżnieniu od ścieżki reskanu w `creator_web.py`); rozważyć jawne opcje i zachowanie puli.

Opcjonalnie można dostarczyć stan galerii dla ręcznych etykiet miejsc przez `--gallery-state "ścieżka\gallery_state.json"`. Do nowego potoku przekazywana jest wyłącznie bezpieczna etykieta tekstowa; surowe współrzędne z galerii nie są kopiowane do żądania.

### Etap A — opisy wizualne

```powershell
python -m photo_inventory ai describe --project-id "oman-2026"
```

Domyślne uruchomienie to obowiązkowy **dry-run**: pokazuje model, zdjęcia, liczbę partii i pola metadanych, ale nie wysyła żądań ani bajtów obrazów i nie zapisuje plików projektu ani puli do `moments.json`. Aby wykonać analizę, dodaj jawnie `--execute`:

```powershell
python -m photo_inventory ai describe --project-id "oman-2026" --execute
```

Tylko uruchomienie `--execute` zapisuje wybrane ID Vision i sąsiednie alternatywy do `moments.json`; zapis następuje przed wywołaniami API i pozostaje także wtedy, gdy nic nie czeka na opis. To jest właściwy handoff puli. To **intencjonalna zmiana zachowania**: sekwencja „dry-run → `run_concepts`” nie przenosi już puli; `run_concepts` używa `vision_photo_ids` zapisanych przed dry-runem.

Zdjęcia i klipy są wybierane w chronologicznej kolejności, a następnie wysyłane w osobnych pulach — partie są jednorodne i liczą najwyżej 10–15 elementów (domyślnie 12). Przy dużych zbiorach `max_vision_photos` (domyślnie 150) ogranicza wybór przed podziałem na partie, a `--max-vision-photos 0` wyłącza limit. Lokalna preselekcja zdjęć ocenia ostrość i ekspozycję, wybiera reprezentacje z różnych burstów i rozdziela miejsca między epizody; do Etapu B trafia też `burst_id`, dzięki czemu storyboard unika prawie identycznych ujęć z tej samej serii obok siebie. Oryginały pozostają lokalne; do modelu trafia tylko podgląd JPEG do 1024 px bez EXIF.

Każdy element żądania otrzymuje alias `D01`…`DN`; metadane i odpowiedź modelu używają aliasu zamiast `photo_id`, a etykieta `Obraz D01:` lub `Tryptyk D01:` stoi bezpośrednio przed JPEG. Zdjęcia przekazują `taken_at`, `place_label` i opcjonalne `folder_tags`; klipy dodatkowo `media_type`, `duration_s`, `has_audio`, `orientation` i oczyszczoną ścieżkę względną źródła. GPS i ścieżka absolutna nie są wysyłane. Dla wideo arkusz JPEG pokazuje klatki z około 15%, 50% i 85% długości; opis ogranicza się do widocznego ruchu, bez wnioskowania o dźwięku. `vision_notes.json` zachowuje swój dotychczasowy format z `photo_id`; zapisy częściowe i końcowe są w kolejności manifestu `all_photos`, natomiast wysyłanie odbywa się chronologicznie w osobnych pulach. Po każdej ukończonej partii plik jest atomowo zapisywany lokalnie, a wznowienie pomija gotowe opisy. Błędy HTTP 429 respektują `Retry-After` (do 65 s), a 429 po wyczerpaniu prób wyświetla powód, rozróżnienie limitu minutowego/RPM i dziennego/RPD (jeśli da się je ustalić) oraz wskazówkę zmiany `model`/`vision_model`; błędy 5xx używają wykładniczego opóźnienia.

### Read-only audyt zapisanych opisów Vision

```powershell
python tools/audit_vision_notes.py --project-dir "data/story_projects/oman-2026"
python tools/audit_vision_notes.py --projects-root "data/story_projects"
```

`--project-dir` pokazuje szczegóły wpisów STRONG/WEAK oraz par exact i near; `--projects-root` wypisuje wyłącznie tabelę. WEAK zawiera wszystkie wpisy STRONG, więc te liczniki nachodzą na siebie i nie wolno ich sumować. Audyt jest heurystyczny: 0 STRONG nie dowodzi, że opisy są czyste. Near-duplicate Jaccard tokenizuje wszystkie ciągi alfanumeryczne Unicode, bez filtra długości; próg 0,60 jest konwencją raportowania, nie wynikiem strojenia i może dawać inne wyniki niż wcześniejsze ręczne skrypty.

Kontekst par pochodzi z `moments.json` zbudowanego przez `build_moments`: domyślny próg epizodu to 60 minut (`moment_gap_minutes=60`), a burstu 90 sekund (`burst_gap_seconds=90`). **Dla zdjęć z poprawnie sparsowanym `taken_at` burst to łańcuch chronologicznie sąsiednich zdjęć, w którym każda przerwa między kolejnymi zdjęciami wynosi najwyżej `burst_gap_seconds`; przerwa większa niż 90 sekund rozpoczyna nowy burst, więc pojedyncze zdjęcie jest burstem jednoelementowym.** Cały taki łańcuch może trwać dłużej niż 90 sekund. Zdjęcia bez parsowalnej daty są grupowane według folderu nadrzędnego, a cała grupa z folderu trafia do jednego burstu — to nie jest dowód bliskości czasowej. Dwa datowane zdjęcia odległe o ok. 400 sekund bez zdjęć pośrednich mogą być w tym samym momencie, ale w różnych burstach; przy pośrednich zdjęciach łączących łańcuch mogą należeć do tego samego burstu. `same_burst` oznacza wspólny burst, `same_moment` — wspólny moment, ale brak potwierdzenia wspólnego burstu, `different` — różne momenty, a `unknown` — brak poprawnych danych momentów. Brak lub uszkodzenie momentów daje klasyfikację `unknown`, a nie `different`.

### Etap B1/B2 — koncepcje i storyboard

Opcjonalnie wygeneruj 3 różne koncepcje oraz konkretne pytania pomocnicze:

```powershell
python -m photo_inventory ai concepts --project-id "oman-2026" --execute
```

Odpowiedzi można potem przekazać jako tekst lub ścieżkę pliku, wybierając koncepcję:

```powershell
python -m photo_inventory ai storyboard --project-id "oman-2026" `
  --concept 2 --answers "To był stary targ; wpadka z parasolem była nasza" --pace naturalne --execute
```

Notatki są opcjonalne. `--facts` przyjmuje zarówno dotychczasowe `fakty.md` z `[F1]`, jak i zwykłe zdania/akapity; jeśli nie podano pliku, etap może działać bez notatek. Model nie może wyprowadzać nazw miejsc, imion ani faktów ze zdjęć. Jawne odpowiedzi w `--answers`, informacje w `--feedback` i notatki użytkownika są zaufanymi wskazówkami — mogą podawać imiona lub nazwy miejsc także bez osobnego pliku `--facts`. Podczas poprawek można podać np. `--feedback "wyrzuć jedzenie, daj więcej gór i mniej patosu"`; AI przerobi istniejący storyboard, zachowując pozostałe wybory. Jeśli nie podasz `--pace` ani `--concept`, poprawka odziedziczy zapisane tempo i koncepcję. Wynik zapisze po jawnym `--execute`.

Liczbę scen kontrolują `min_scenes` i `max_scenes` w `config.yaml` (domyślnie 25–35; bezpieczne maksimum 65); opcje `--min-scenes` i `--max-scenes` pozwalają testować różne długości z tej samej puli zdjęć. `--pace` przyjmuje `spokojne`, `naturalne` (domyślne) lub `dynamiczne` i jest zapisywane w `storyboard.json`. Tempo wpływa na sugerowany czas scen i domyślny czas przejścia renderera; dodaj `render.transition_s` do konfiguracji tylko wtedy, gdy chcesz jawnie zablokować własny czas przejścia.

Zdjęcia mają domyślnie krótki, konkretny podpis; pusty `caption` jest rzadkim wyjątkiem montażowym (np. drugie ujęcie tej samej chwili po kadrze wprowadzającym albo pojedyncza pauza po kilku podpisanych zdjęciach). Nie używaj pustego otwarcia/zamknięcia ani dwóch pustych zdjęć pod rząd; dla maksymalnie 12 zdjęć dopuść 0–1 pusty podpis, w dłuższym filmie najwyżej około 10–15%, a przy klipach wideo najlepiej nie wyciszaj zdjęć. Puste podpisy są oznaczane w `storyboard_preview.html`, nie tworzą paska napisów ani mowy i nie skracają sceny. Opcjonalne `silent` w odpowiedzi Kroku 2 jest jedynie instrukcją generowania: zostaje scalone z `caption` i nie jest zapisywane w storyboardzie. Wygenerowane `style_metrics` są migawką; ręczna edycja ich nie przelicza. Do świeżego, tylko do odczytu porównania użyj:

```powershell
python tools/eval_storyboard_style.py --label "przed=porownanie/przed/storyboard.json" --label "po=porownanie/po/storyboard.json"
```

Podmień ścieżki na dwa porównywane storyboardy (można też wskazać katalog projektu). Ewaluator liczy heurystyki od nowa z `scenes`; to nie jest ocena jakości narracji. Ton ma być naturalny, ciepły, lekko ciekawostkowy, bez katalogowego lukru i frazesów. `facts_used` może zawierać wyłącznie istniejące identyfikatory `[F#]` (bez nawiasów); luźne notatki nie są traktowane jako identyfikatory faktów. Surowy GPS, `relative_path`, `preview_path` ani `source_root` nie trafiają do API.

### Etap C — lokalny renderer MP4

Renderer używa Pillow do orientacji EXIF, przygotowania kadrów i napisów, a FFmpeg/ffprobe do montażu oraz kodowania. Nie wymaga MoviePy ani ImageMagick. Zainstaluj parser YAML i dostępny w systemie FFmpeg (programy `ffmpeg` oraz `ffprobe` muszą być w `PATH`):

```powershell
python -m pip install -e ".[render]"
```

Najpierw sprawdź projekt i pełną oś czasu bez kodowania:

```powershell
python -m photo_inventory render --project-id "oman-2026" --dry-run
```

Szybki podgląd pierwszych dwóch scen (intro, napisy końcowe i THE END pozostają):

```powershell
python -m photo_inventory render --project-id "oman-2026" --profile draft --limit 2
```

Render finalny z lokalną muzyką i napisami końcowymi:

```powershell
python -m photo_inventory render --project-id "oman-2026" --profile final `
  --music "D:\Music\podroz.mp3" --credits credits.yaml
```

Domyślne wyjścia to `data/story_projects/<id>/output_draft.mp4` i `output_final.mp4`; istniejący plik wymaga `--force`. `config.yaml` zawiera profile 1080p/30 fps i 1440p/30 fps (profil final można zmienić na 4K), styl tła pionowych kadrów, fontu, napisów, przejść i muzyki. Napisy domyślnie używają stylu `cinema`: białych liter z obrysem i miękkim cieniem, ustawionych nisko z marginesem ok. 4,5% wysokości kadru. Dostępne są także `adaptive` (ciemne litery z jasną poświatą na równym, bardzo jasnym tle; w pozostałych przypadkach białe litery z obrysem i cieniem), `shadow` oraz `box`. Ruch Ken Burns domyślnie wykorzystuje zoom 1,00–1,18 i nieco większy naprzemienny pan; konfigurowalny supersampling `ken_burns_supersample` wynosi 2× (dozwolone 1–3×, z limitem 7680 px szerokości renderu pośredniego), a skalowanie w dół nadal używa filtra Lanczos. Intro i THE END trwają domyślnie po 3 sekundy. Czas przejścia domyślnie wynika z `pace` w storyboardzie (spokojne 1,2 s, naturalne 1,0 s, dynamiczne 0,7 s); opcjonalne `render.transition_s` jawnie nadpisuje tę wartość, a lista `transitions` jest stosowana cyklicznie do kolejnych `xfade` (przejścia do czerni oraz z czerni używają `fade`). Plansza tytułowa wygasa do czerni, a pierwsze zdjęcie rozjaśnia się z czerni przez `first_scene_fade_in_s` (domyślnie 1,5 s). Ostatnie zdjęcie wygasa przez `last_scene_fade_out_s` (domyślnie 2 s), po czym `pre_credits_black_s` (domyślnie 1 s) ustala czystą czarną przerwę przed planszą credits. Przewijanie credits ma domyślną prędkość 70 px/s przy 1080p, skalowaną według wysokości wyjścia; cały zwój startuje tuż pod dolną krawędzią i kończy się po przejściu całkowicie nad górną krawędzią, bez dodatkowego zatrzymania. Odstęp między metadanymi filmu a pierwszą sekcją jest zwiększony. `render.threads: 0` (domyślnie) pozostawia dobór liczby wątków FFmpeg w trybie automatycznym; można podać dodatnią wartość, aby ją ograniczyć. Domyślnie zdjęcia pionowe dostają rozmyte, przyciemnione tło z tego samego zdjęcia. Intro, podpisy, płynne przejścia, przewijane credits i THE END są składane deterministycznie; bez pliku muzycznego wynik jest bez ścieżki audio.

W interfejsie (Krok 3) wynik ma stałą nazwę po projekcie: `<projekt>_draft.mp4` albo `<projekt>_final.mp4`. Ponowny render tego samego profilu nadpisuje plik, a pobieranie używa tej samej nazwy. Starsze pliki `output_*.mp4` nie są usuwane automatycznie.

„Szybki test (~30 s)” renderuje krótki fragment od wybranej sceny (bez intro, napisów końcowych i THE END) do `data/story_projects/<id>/test_renders/`. Testy można odtworzyć, pobrać lub usunąć z listy w Kroku 3; nie zmieniają głównego pliku filmu.

Skopiuj `credits.example.yaml` do lokalnego `credits.yaml` albo przygotuj plik `.md`; oba formaty mogą zawierać podtytuł, rok oraz sekcje końcowe. `credits.yaml`, pliki credits Markdown i wszystkie `*.mp4` są ignorowane przez Git. Renderer czyta oryginały wyłącznie do odczytu i nigdy nie zapisuje po stronie źródła.
