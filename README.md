# Inwentaryzacja zdjęć podróżnych — etap 1

Minimalny, lokalny moduł CLI do **read-only** spisu plików zdjęciowych. Nie wykonuje cullingu, oceniania jakości, analizy twarzy/AI, generowania historii ani montażu wideo.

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

Testy (syntetyczne obrazy tworzone w katalogu tymczasowym; bez prywatnych zdjęć):

```powershell
python -m unittest discover -s tests -v
```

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

Filtry obejmują dzień EXIF, strefę, decyzję i wyszukiwanie ścieżki; można też pokazać tylko wybraną strefę, ją ukryć albo ukryć zdjęcia w określonym promieniu od strefy odniesienia. Pliki bez poprawnego GPS lub daty pozostają widoczne w grupach „Bez GPS” / „Bez daty EXIF”; nie są po cichu odrzucane. Dzień pochodzi z EXIF. Program nie wylicza strefy czasowej. Decyzje `keep`, `maybe`, `reject`, notatki i etykiety stref są zapisywane w tle lokalnie.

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

## Python 3.14 / Windows

Kod używa wyłącznie standardowej biblioteki Pythona oraz Pillow. Wymaganie `Pillow>=12` wynika z oficjalnego wsparcia Pythona 3.14; Pillow publikuje koła Windows dla CPythona 3.14. `pillow-heif` pozostaje opcjonalny. Źródła: [wsparcie Python 3.14 w Pillow 12](https://pillow.readthedocs.io/en/latest/releasenotes/12.0.0.html), [macierz platform Pillow](https://pillow.readthedocs.io/en/stable/installation/platform-support.html), [koła pillow-heif](https://pypi.org/project/pillow-heif/1.8.1/). Testy w tym środowisku uruchomiono na Pythonie 3.13.18/Linux, a nie na Windows/Pythonie 3.14; plik `.github/workflows/tests.yml` konfiguruje testy dla Windows/Python 3.14 po uruchomieniu CI w repozytorium.
