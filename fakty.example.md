# Prywatne fakty do storyboardu

Skopiuj ten szablon do `fakty.md` i uzupełnij samodzielnie. Plik `fakty.md` jest ignorowany przez Git, a jego treść zostanie wysłana do Gemini dopiero po jawnym uruchomieniu `ai concepts --execute` lub `ai storyboard --execute`. Formalny układ poniżej jest opcjonalny: możesz zamiast niego wpisać zwykłe zdania, akapit albo pozostawić notatki puste. Znaczniki `[F1]`, `[F2]` zachowują kompatybilność i są wymagane tylko wtedy, gdy storyboard ma wykazywać użycie potwierdzonego faktu.

Nie wpisuj tu surowych współrzędnych GPS ani lokalnych ścieżek dyskowych. W „Mapowaniu folderów” używaj samych nazw folderów (takich jak te widoczne jako tagi), nie pełnych ścieżek.

## Kontekst filmu

- Temat: [uzupełnij]
- Ton: [uzupełnij]
- Język: polski

## Mapowanie folderów

- [nazwa folderu] — [potwierdzone znaczenie lub kontekst]

## Potwierdzone fakty

- [F1] [wpisz jeden krótki, potwierdzony fakt]
- [F2] [wpisz kolejny potwierdzony fakt; usuń, jeśli niepotrzebny]

Każdy fakt, z którego storyboard korzysta, musi mieć własny, unikalny identyfikator `[F1]`, `[F2]`, itd. `facts_used` w każdej scenie będzie zawierać identyfikatory użytych faktów bez nawiasów, np. `F1`.

## Zakazy

- Nie zgaduj nazw miejsc, osób, potraw, dat ani anegdot.
- Nie utożsamiaj braku GPS z pobytem w hotelu ani z mniejszą ważnością zdjęcia.
- Gdy lokalizacja lub kontekst zdjęcia nie są potwierdzone, użyj neutralnego komentarza do tego, co widać, i oznacz scenę `uncertain: true`.
- [dopisz własne zakazy lub rzeczy, których nie wolno sugerować]
