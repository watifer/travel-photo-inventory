# Baza historyczna i pilotaż stylu storyboardu

Wartości poniżej pochodzą z lokalnych przebiegów. `first_person_plural_opener` to przybliżona heurystyka, nie ocena jakości. Małe próby są zmienne i część wyników pochodzi z wejść celowo lub przypadkowo skażonych.

## PR #32 — baza po commicie 7 (`d18e53d`)

| Zestaw | Cisza na zdjęciach | Śr. słów | `time_marker` | `catalog` | `see_say` | `first_person_plural_opener` | Fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| Przed c4–7: `MyWOmanie_v1` (n=1) | 0,0% (0/23) | 8,65 | 8,0 | 4,0 | — | — | 0/1 |
| `Oman800_V2`, z wideo (n=3) | 29,3% (27,8–30,0%) | 6,26 | 1,33 | 0,0 | 0,33 | śr. 31,3%; zakres 14,3–64,3% (2/14, 2/13, 9/14) | 0/3; 1× `retries=1` |
| `C_V2`, bez wideo (n=2) | 28,6% (8/28, 8/28) | 6,13 | 0,0 | 0,0 | 0,50 | śr. 35,0% (50,0% / 10/20; 20,0% / 4/20) | 0/2 |
| Odniesienie ręczne: `Odkrycie-sezonu` (n=1) | 43,8% (28/64) | 6,64 | 1,0 | 2,0 | — | 22,2% (8/36) | — |

Kreska oznacza, że dla tego zestawu nie podano wartości; nie jest zerem.

## PR #33 — punkt kontrolny (`2cf0920`, n=1)

`TEST2-OMAN800-V2`: cisza na zdjęciach 30,0% (6/20), średnio 6,50 słowa, `time_marker=5`, `catalog=0`, `see_say=1`, `first_person_plural_opener=14,3%` (2/14), `fallback=False`, `retries=0`, `retry_reasons=[]`, `facts_truncated=False`, `answers_truncated=False`.

To **nie jest czysty benchmark**. W klonie `TEST2-OMAN800-V2` `vision_notes.json` błędnie przypisuje zdjęciu `20261202_122856.jpg` opis klipu o mgle, choć miniatura pokazuje suchy skalny nawis bez śladu mgły. Kadr prawdopodobnie stał się przez tę notatkę kotwicą beatu 3 i mimo widocznej miniatury (`uncertain=False`) otrzymał podpis „W górach gęsta mgła całkowicie zasłoniła przepaść.” W trzech historycznych ekspozycjach tego kadru wystąpiły dwa podpisy z mgłą (`oman800_r2`, PR #33) i jedno poprawne wyciszenie (`oman800_r3`). To celowa pułapka testowa, później użyta w pilotażu A/B; Commit 3b, który próbował narzucić pierwszeństwo miniatury, został wycofany.

## Pilotaż A/B — `TEST2-OMAN800-V2`

Koncepcje 1 i 2, `n=2` na komórkę (`n=4` na ramię), model `gemini-3.8-flash`, `--narrator we`, bez odpowiedzi użytkownika. Łącznie `fallback=0/12`. Ramiona: `armA_base` (`2cf0920`), `armB_3a` (`759982f`) i `armC_3ab` (`0659f5c`, obecnie wycofany).

| Wskaźnik | `armA_base` (`2cf0920`) | `armB_3a` (`759982f`) | `armC_3ab` (`0659f5c`, wycofany) |
|---|---:|---:|---:|
| `retries` | 2/4; `max_tokens` w `c1_r1` i `c2_r1` | 0/4 | 0/4 |
| `122856.jpg` — pułapka mgły | 0/2 | 0/2 | 0/4 (3× cisza; +1 kontrolny 0/1) |
| Przesadny podpis z mgłą na innym zdjęciu | 1: `20261202_151823.jpg` | 0 | 2: `20261202_152933.jpg` w obu przebiegach Koncepcji 2 |
| Nazwy spoza źródeł w podpisach zdjęć | 0 | 0 | 0 |
| Cisza na zdjęciach | 29,5% | 28,9% | 27,6% |
| Śr. słów | 6,02 | 5,95 | 6,37 |
| `time_marker` | 0,75 | 0,00 | 1,00 |
| `see_say` | 0,25 | 0,00 | 0,00 |
| `first_person_plural_opener` | 27,9% (23,1–38,5%) | 44,8% (35,7–69,2%; pik `c2_r1` / `SET_06`) | 27,4% (7,7–46,2%) |
| Śr. imion | 0,50 | 1,25 | 1,50 |

### Odrzucona seria wstępna

Pierwsza seria uruchomień A/B użyła `mklink /J` dla `previews/`; w przebiegach tej serii wystąpił fallback Kroku 2. Seria została odrzucona jako **błąd infrastruktury testowej**, nie wynik modelu.

## Kontrola samego 3a — kopia `My-w-Omanie`

Koncepcja 1, `--narrator we`, `n=3`; użyto `state.answers` z `creator_state.json`.

- `fallback=0/3`; `retries=1/3` (`r2`, `retry_reasons=['max_tokens']`).
- Cisza 30,1% (zakres 30,0–30,4%); średnio 6,14 słowa (5,56–6,43); `see_say=0/3`; `time_marker=1,67`; podpisy z mgłą 0/3.
- `first_person_plural_opener=18,4%`: 7,1%, 12,5%, 35,7% — żaden z trzech przebiegów nie przekroczył 40%. W trzech wcześniejszych przebiegach bez `answers` średnia wyniosła 43,5% (26,7–57,1%).

**Odpowiedzi użytkownika i imiona:** `Wadi Cafe` pojawiło się 3/3 przy kadrach kawiarni (`20261202_130250.jpg` / `20261202_130537.jpg`); `Wadi Darbat` 1/3 przy środowym wyjeździe autem MG (`20261202_100501.jpg`). Hierarchia 3a nie tłumi odpowiedzi użytkownika. Brak ramienia bazowego na tym projekcie nie pozwala jednak wnioskować o poprawie względem bazy. `Al Fazayah` nie jest testem — niedzielna plaża nie weszła do wybranych scen. Przypisanie imienia `Jurand` w `r3 #10` (`20261130_122949.jpg`) autor projektu zweryfikował jako poprawne; mechanizm opiera się na notatkach i kontekście, nie na fakcie widocznym w kadrze, więc pozostaje ryzyko błędnego przypisania imienia na zdjęciu z obcymi osobami.

## Granice dowodów i obserwacje

- Pilotaż A/B uruchamiał pełny Etap B, bez zamrożonego Kroku 1 (`n=2` na komórkę). Różnic nie można w pełni przyczynowo przypisać wyłącznie promptowi Kroku 2.
- Wszystkie przebiegi `TEST2-OMAN800-V2` używały celowo zatrutego wejścia: `vision_notes.json`, `story_concepts.json` i przesuniętego czasu `.mp4`.
- Pierwotna pułapka `122856.jpg` nie odtworzyła się w bazie (`0/2`). Trzy wyciszenia w ramieniu C nie dowodzą skuteczności 3b, bo ramiona A i B opisały kadr poprawnie. `0/4` przesadzonych podpisów z mgłą w B to przy małej próbie brak sygnału szkody, nie dowód korzyści.
- Podpisy z mgłą na `20261202_152933.jpg` (C, 2/2 w Koncepcji 2) i `20261202_151823.jpg` (A, 1/2) opisujemy jako **przesadzone względem kadru**, nie jednoznaczne halucynacje: mleczne niebo mogło być niskimi chmurami po klipie z mgłą o 15:12. Sygnał migracji w C nie jest statystycznie potwierdzony przy `n=2`, ale wystarczył, by wstrzymać 3b.
- Plansze `title_card` powstają w Kroku 1 i nie widzą miniatur, dlatego podlegają osobnemu kryterium nazw niż podpisy Kroku 2 (np. `Dhofaru` wyłącznie na `title_card`).
- Odczyt `Ain-Hasheer` z tablicy szlaku (`20261202_135336.jpg`) zaobserwowano w ramieniu C (`3a+3b`), ale nie odtworzono w B; nie jest to potwierdzone działanie samego 3a.
- Nie ma potwierdzonej poprawy narracyjności po 3a. Przegląd `blind_review.txt` nie był niezależną ślepą oceną człowieka (częściowe odtajnienie nastąpiło po audycie automatycznym). W kontroli `My-w-Omanie` znaczna część podpisów nadal opisywała kadr (w `r2` około 8/14).
- Metryka `first_person_plural_opener` liczy tylko pierwsze słowo, podczas gdy model przesuwał czasownik na drugą pozycję („W Salalah zwiedzamy…”, „W marinie oglądamy…”). Ręczny szacunek udziału dla czasownika w 1. os. l.mn. w dowolnym miejscu podpisu wyniósł około 36–57% (`8/16`, `5/14`, `8/14`); to **szacunek recenzenta, nie metryka narzędzia**.

## Status 3b i reguła ponownej oceny

Commit 3b (`0659f5c`) został wycofany przez `git revert 0659f5c`. Oryginalny commit pozostaje w historii PR #34. Osobnej gałęzi `archive/pr34-3b-miniature-precedence` nie utworzono ani nie wypchnięto w tej sesji; PR pozostaje na przypisanej gałęzi Arena.

3b można ponownie oceniać dopiero po naprawie `ai describe` i obsługi stref czasowych `.mp4`, na czystych wejściach oraz z zamrożonym wynikiem Kroku 1. **Reguła decyzji przed następną serią:** traktować 3b jako kandydata do przywrócenia wyłącznie wtedy, gdy w sparowanych przebiegach na tych samych zamrożonych szkicach nie ma nieuzasadnionych twierdzeń wizualnych na wcześniej wskazanych kadrach kontrolnych (`122856.jpg`, `152933.jpg`, `151823.jpg`), nie pojawia się migracja takich twierdzeń na inne zdjęcia, odpowiedzi i poprawnie ugruntowane imiona są zachowane, a fallback/retries nie pogarszają się względem 3a. W przeciwnym razie pozostawić 3b wycofany. Mała próba ma charakter jakościowej bramki, nie testu istotności statystycznej.

## Backlog stylu i techniczny

- Opracować bezpieczną regułę przypisywania imion do kadrów — ryzyko błędnego przypisania na zdjęciach z obcymi osobami; bez zmian w kodzie tego PR.
- Zbadać zdublowanie informacji między planszą a kolejnym podpisem (np. w `r2`: „Niedzielna wyprawa terenowa” + „Niedzielną trasę bezdrożami…”; „Poniedziałkowe zabytki Salalah” + „W poniedziałek zwiedzamy…”).
- Zbadać przyczynę `max_tokens` w Kroku 2 (A 2/4, B 0/4, C 0/4, kontrola 3a 1/3), w tym czy `thinking` dzieli budżet z `max_output_tokens`; dopiero potem rozważać zmianę limitu.
- **Znane ryzyko:** po cofnięciu 3b reguła `audio=muted` wraca do pełnej siły, bez zawężenia transferu do faktów niewizualnych. Po naprawie stref czasowych `.mp4` wykonać jej dedykowany test na osobnym klonie.
