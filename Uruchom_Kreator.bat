@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
  echo Nie znaleziono srodowiska .venv.
  echo Najpierw zainstaluj projekt wraz z dodatkami AI i render:
  echo   py -m venv .venv
  echo   .venv\Scripts\python -m pip install -e ".[ai,render,heif]"
  echo.
  echo Klucz Gemini mozesz zapisac pozniej w Ustawieniach Kreatora.
  pause
  exit /b 1
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
  echo Nie udalo sie aktywowac .venv.
  pause
  exit /b 1
)
if not defined GEMINI_API_KEY echo Klucz Gemini nie jest ustawiony w zmiennych systemowych. Mozesz zapisac go bezpiecznie w Ustawieniach Kreatora.
python -m photo_inventory creator %*
if errorlevel 1 (
  echo.
  echo Kreator zakonczyl prace z bledem. Sprawdz powyzszy komunikat.
  pause
)
endlocal
