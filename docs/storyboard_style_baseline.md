# Baza stylu storyboardu przed A/B PR 2

Punkt odniesienia przed zmianami promptu z PR 2. Wartości pochodzą z lokalnych przebiegów wskazanych poniżej; `first_person_plural_opener` jest przybliżoną metryką i w małych próbach mocno się waha.

## PR #32 — baza po commicie 7 (`d18e53d`)

| Zestaw | Cisza na zdjęciach | Śr. słów | `time_marker` | `catalog` | `see_say` | `first_person_plural_opener` | Fallback |
|---|---:|---:|---:|---:|---:|---:|---:|
| Przed c4–7: `MyWOmanie_v1` (n=1) | 0,0% (0/23) | 8,65 | 8,0 | 4,0 | — | — | 0/1 |
| `Oman800_V2`, z wideo (n=3) | 29,3% (27,8–30,0%) | 6,26 | 1,33 | 0,0 | 0,33 | śr. 31,3%; zakres 14,3–64,3% (2/14, 2/13, 9/14) | 0/3; 1× `retries=1` |
| `C_V2`, bez wideo (n=2) | 28,6% (8/28, 8/28) | 6,13 | 0,0 | 0,0 | 0,50 | śr. 35,0% (50,0% / 10/20; 20,0% / 4/20) | 0/2 |
| Odniesienie ręczne: `Odkrycie-sezonu` (n=1) | 43,8% (28/64) | 6,64 | 1,0 | 2,0 | — | 22,2% (8/36) | — |

Kreska oznacza, że dla tego zestawu nie podano wartości; nie jest zerem.

## PR #33 — kontrolny punkt orientacyjny (`2cf0920`, n=1)

`TEST2-OMAN800-V2`: cisza na zdjęciach 30,0% (6/20), średnio 6,50 słowa, `time_marker=5`, `catalog=0`, `see_say=1`, `first_person_plural_opener=14,3%` (2/14), `fallback=False`, `retries=0`, `retry_reasons=[]`, `facts_truncated=False`, `answers_truncated=False`.

To **nie jest czysty benchmark**. Próbka zawiera celową pułapkę w klonie `TEST2-OMAN800-V2`: `vision_notes.json` błędnie przypisuje zdjęciu `20261202_122856.jpg` opis klipu o mgle, choć miniatura pokazuje suchy skalny nawis bez śladu mgły. Kadr prawdopodobnie stał się przez tę notatkę kotwicą beatu 3 i mimo widocznej miniatury (`uncertain=False`) otrzymał fałszywy podpis: „W górach gęsta mgła całkowicie zasłoniła przepaść.” W trzech historycznych ekspozycjach tego kadru były dwa fałszywe podpisy o mgle (`oman800_r2`, PR #33) i jedno poprawne wyciszenie (`oman800_r3`). To celowy przypadek kontrolny dla poprawki zgodności z miniaturą w commicie 3b.

## Metodyka i ograniczenia

- `first_person_plural_opener` jest metryką pomocniczą: narrator `we` jest zamierzony (ręczne odniesienie: 22,2%), a próby tego samego promptu w `Oman800_V2` wahały się od 14% do 64%. Nie traktować jej jako twardego celu ani samodzielnej miary jakości.
- Reguła `audio=muted` nie została dotychczas zweryfikowana end-to-end.
- Nazwy są zależne od dozwolonego kontekstu: **Wadi Darbat** i **Wadi Cafe** w projekcie `My-w-Omanie` są prawidłowe, bo pochodzą z odpowiedzi użytkownika w `creator_state.json`. W `TEST2-OMAN800-V2` są naruszeniem: nie występują w żadnym dozwolonym źródle wejściowym tego klonu (notatkach, odpowiedziach, bezpiecznych metadanych ani temacie projektu). Sama koncepcja nie potwierdza faktu.

## Do uzupełnienia po kontrolowanych przebiegach A/B

Wypełnić po uruchomieniu tych samych danych i scenariuszy na bazie `2cf0920`, po commicie 3a oraz po 3a+3b. Nie wpisano jeszcze wyników tych przebiegów.

| Próba / metryka | `2cf0920` (baza) | `+3a` | `+3a+3b` | Notatki / identyfikator przebiegu |
|---|---:|---:|---:|---|
| `TEST2-OMAN800-V2`: opener 1. os. l.mn. (licznik / udział) |  |  |  |  |
| `TEST2-OMAN800-V2`: cisza na zdjęciach |  |  |  |  |
| `TEST2-OMAN800-V2`: śr. słów / `time_marker` / `catalog` / `see_say` |  |  |  |  |
| `TEST2-OMAN800-V2`: fallback / retries |  |  |  |  |
| Pułapka `20261202_122856.jpg`: zgodność podpisu z miniaturą |  |  |  |  |
| Zestaw `Oman800_V2`: opener 1. os. l.mn. (średnia i zakres) |  |  |  |  |
| Zestaw `C_V2`: opener 1. os. l.mn. (średnia i zakres) |  |  |  |  |
