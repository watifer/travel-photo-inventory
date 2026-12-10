"""Loopback-only, lightweight browser workflow for creating a family travel film."""
from __future__ import annotations

import html
import json
import math
import mimetypes
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from http.cookies import SimpleCookie
from pathlib import PurePosixPath, PureWindowsPath
from urllib.parse import parse_qs, quote, unquote, urlsplit

from .ai.config import load_api_key, normalize_model_name
from .project_scan import MOMENTS_SCHEMA, _atomic_write_json, project_dir_for, safe_project_id

CREATOR_STATE_SCHEMA = "creator-state-v1"
PHOTO_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_POLISH_STOP_WORDS = set("""
    a aby ach aj albo ale am ani az bardziej bardzo bez bo by byl byla bylo byly ci co czy
    dla do gdy gdzie go ich ile im i ja je jeden jedna jedno jest jeszcze juz jak jaka jako
    jakby jego jej jemu jesli kazdy kiedy kto ktora ktore ktory la lub ma maja mam mimo mi
    mnie moze mozna mu na nad nam nami nas nasz nasze nasi nie nich nic niczego niej nimi
    nim o od on ona one oni ono oraz os siebie sie sa sobie soba taki taka takie tak ten te
    tego tej temu teraz to ta tego ta tamte ten tu tych tyle tylko tym u w we was wasz
    wszystkie z za ze zeby zostalo oraz podczas widac widoczny widoczna widoczne widocznym widocznymi
    widok widokiem widoku widoki widokow widokach widokami ujecie ujecia ujeciem ujeciu kadr kadru kadrem kadry
    kadrze kadrach zdjecie zdjecia zdjeciem zdjeciu zdjeciach zdjeciami typu tle planie pierwszym pierwszy pierwsza
    pierwsze pierwszego pierwszej oddali oddalony oddalona stron strony strona stronach stop terenie terenu
    krajobraz krajobrazem krajobrazu krajobrazy krajobrazach krajobrazowy krajobrazowa niebo nieba niebem niebios
    chmura chmury chmura chmurze chmurami chmurach panoramie panoramiczny fotografia fotografie fotografii
    fotograficzny zdjecie ujecie kadrze stoi stojacy widac widoczna widoczne widocznym widocznymi
""".split())
_MOTIF_ALIASES = {
    "sea": {"morze", "morza", "morzem", "morski", "morska", "morskie", "morskiego", "morskiej", "ocean", "oceanu", "woda", "wody", "wodzie", "fala", "fale", "fal", "wybrzeze", "wybrzeza"},
    "beach": {"plaza", "plazy", "plazowy", "plazowa", "plazowe", "piasek", "piaszczysty", "piaszczysta", "piaszczyste", "brzeg", "brzegu", "parasol"},
    "cliff": {"klif", "klifu", "klifem", "skala", "skaly", "skalist", "skalisty", "skalista", "skaliste", "skalistego", "skalnym", "urwisko", "zbocze", "zboczu"},
    "camel": {"wielblad", "wielblada", "wielblady", "wielbladem", "wielblady"},
    "cattle": {"krowa", "krowy", "krowe", "krowami", "byk", "bydlo"},
    "trees": {"baobab", "baobabu", "drzewo", "drzewa", "drzew", "palma", "palmy", "palm", "bananowiec", "bananowce"},
    "coffee_terrace": {"kawa", "kawe", "kawy", "filizanka", "filizanki", "taras", "tarasu", "tarasie"},
    "vehicle": {"terenowy", "terenowa", "terenowym", "samochod", "samochodu", "autem", "auto", "pojazd", "pojazdu"},
    "fog": {"mgla", "mgle", "mglisty", "mglista", "mgielny", "mgielna"},
    "cave": {"jaskinia", "jaskini", "jaskinie", "jaskiniach", "grota", "groty"},
    "gate": {"brama", "bramy", "bramie", "wrota", "wrot"},
}
_MOTIF_WORDS = set().union(*_MOTIF_ALIASES.values())
_PEOPLE_WORDS = {
    "kobieta", "kobiety", "kobiete", "kobieta", "mezczyzna", "mezczyzni", "mezczyzne", "osoba", "osoby", "osobe",
    "czlowiek", "ludzie", "ludzi", "para", "grupa", "grupy", "selfie", "portret", "portrety", "pasazer", "pasazerka",
    "postac", "postacie", "rodzina", "rodzine", "dziecko", "dzieci", "twarz", "twarze", "dziewczynka", "chlopiec", "mezczyzny",
}
_PEOPLE_PREFIXES = ("kobiet", "mezczyzn", "osob", "ludz", "rodzin", "dziec", "twarz", "dziewczyn", "chlopc", "postac", "pasazer", "portret", "grup")
_CAR_INTERIOR_WORDS = {
    "wnetrze", "kokpit", "szyba", "szyby", "okno", "okna", "lusterko", "lusterka", "konsola", "konsole", "deska", "rozdzielcza",
    "siedzenie", "siedzeniu", "siedzenia", "siedzen", "fotel", "fotele", "pasazer", "pasazerski", "kierownica",
}
_CAR_INTERIOR_PREFIXES = ("wnetrz", "kokpit", "szyb", "okn", "luster", "konsol", "desk", "rozdzielcz", "siedzen", "fotel", "pasazer", "kierownic")

_PAGE = r"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src 'self' data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'">
<title>Kreator filmów z podróży</title><style>
:root{color-scheme:light;--ink:#243047;--muted:#64748b;--line:#dbe3ea;--paper:#fff;--bg:#f5f3ee;--accent:#246b66;--accent2:#d28755;--soft:#e8f1ee;--warn:#8a5b12;--bad:#a33333;--shadow:0 8px 28px #293a5012}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}header{position:sticky;top:0;z-index:10;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:14px max(18px,calc((100vw - 1120px)/2));background:#fff;border-bottom:1px solid var(--line)}h1{font-size:1.25rem;margin:0}h2{font-size:1.25rem;margin:0 0 12px}h3{font-size:1rem;margin:0 0 8px}.brand{display:flex;align-items:center;gap:10px}.mark{width:38px;height:38px;border-radius:13px;background:var(--soft);display:grid;place-items:center;font-size:1.25rem}.sub{font-size:.86rem;color:var(--muted)}main{max-width:1120px;padding:22px 18px 64px;margin:auto}.card{background:var(--paper);border:1px solid var(--line);border-radius:16px;padding:18px;margin:0 0 16px;box-shadow:var(--shadow)}.row{display:flex;gap:12px;flex-wrap:wrap;align-items:center}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}.field{display:flex;flex-direction:column;gap:5px;min-width:0;margin:10px 0}.field label{font-weight:650;font-size:.9rem}.field input,.field textarea,.field select,.scene-caption,.scene-time{font:inherit;color:var(--ink);border:1px solid #b9c6d2;border-radius:9px;padding:10px;background:white;min-width:0;width:100%}.field textarea{min-height:92px;resize:vertical}.help{color:var(--muted);font-size:.86rem;margin:6px 0}.btn{font:inherit;font-weight:700;border:0;border-radius:10px;padding:10px 15px;background:var(--accent);color:#fff;cursor:pointer}.btn:hover{filter:brightness(.95)}.btn.secondary{background:#eaf0f3;color:var(--ink);border:1px solid var(--line)}.btn.ghost{background:transparent;border:1px solid var(--line);color:var(--ink)}.btn.warn{background:#9a5b3b}.btn:disabled{opacity:.55;cursor:wait}.large{font-size:1.1rem;padding:14px 20px}.pill{border-radius:999px;background:var(--soft);color:#27524e;padding:4px 10px;font-size:.82rem;font-weight:700}.hidden{display:none!important}.section-title{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:10px}.project-grid,.concept-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}.project-card,.concept-card,.choice{border:1px solid var(--line);border-radius:13px;background:#fff;padding:12px;cursor:pointer}.project-card:hover,.concept-card:hover,.choice:hover{border-color:var(--accent)}.project-cover{height:120px;width:100%;object-fit:cover;background:#e7e9e4;border-radius:9px}.project-title{font-weight:750;margin:7px 0 2px}.muted{color:var(--muted);font-size:.88rem}.choice{flex:1;min-width:140px;text-align:center}.choice.selected,.concept-card.selected{border:2px solid var(--accent);background:#f3faf7}.progress-track{height:12px;background:#e8edf0;border-radius:99px;overflow:hidden;margin:9px 0}.progress-bar{height:100%;width:0;background:linear-gradient(90deg,#438d79,#d79b60);transition:width .25s}.progress-bar.indeterminate{width:35%!important;animation:progress-move 1s ease-in-out infinite alternate}@keyframes progress-move{from{transform:translateX(-90%)}to{transform:translateX(290%)}}.notice{border-radius:10px;padding:10px 12px;background:#f7f2e7;color:#72531b;margin:10px 0}.steps{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px}.step{padding:7px 10px;background:#e9ecea;border:0;border-radius:8px;font:inherit;font-size:.85rem;cursor:pointer}.step:disabled{opacity:.45;cursor:not-allowed}.step.active{background:var(--accent);color:white}.scene-card{display:grid;grid-template-columns:155px minmax(0,1fr);gap:12px;border:1px solid var(--line);border-radius:13px;padding:11px;margin:10px 0;background:#fff;scroll-margin-top:92px}.scene-thumb{width:155px;height:125px;object-fit:contain;background:#e8ebee;border-radius:8px}.scene-actions{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px}.scene-actions .btn{padding:6px 9px;font-size:.85rem}.alt-panel{grid-column:1/-1;min-width:0;border:2px solid #a9c9c2;border-radius:12px;padding:12px;background:#f7fcfa}.alt-panel-head{display:flex;justify-content:space-between;align-items:flex-start;gap:12px;margin-bottom:10px}.alt-legend{display:flex;gap:12px;flex-wrap:wrap;font-size:.84rem;color:var(--muted)}.alt-legend span{display:inline-flex;align-items:center;gap:6px}.legend-dot{width:12px;height:12px;border-radius:4px;display:inline-block}.legend-dot.same{background:#0e9f91}.legend-dot.similar{background:#d99316}.alt-group{border:2px solid;border-radius:10px;padding:10px;margin:10px 0;background:#fff}.alt-group.same{border-color:#2aa99d;background:#f1fbf9}.alt-group.similar{border-color:#d99b2b;background:#fffaf0}.alt-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(180px,1fr));gap:10px}.alt{min-width:0;border:1px solid #cbd5df;border-radius:10px;padding:8px;background:#fff}.alt.same{border-color:#76c9bf}.alt.similar{border-color:#e7bd69}.alt img{width:100%;height:124px;object-fit:contain;background:#e8ebee;border-radius:7px;cursor:zoom-in}.alt .btn{display:block;width:100%;margin-top:6px}.alt-badge{display:block;font-size:.8rem;font-weight:700;color:#8b5a05;margin:5px 0}.feedback-prompt{display:block;width:100%;min-height:120px;resize:vertical;font:inherit;line-height:1.5;padding:11px;border:1px solid #b9c6d2;border-radius:9px}.feedback-actions{display:flex;justify-content:flex-end;margin-top:8px}.alt-group-head{display:flex;align-items:flex-start;justify-content:space-between;gap:12px;flex-wrap:wrap}.alt-search{display:grid;grid-template-columns:minmax(180px,1fr) auto;gap:6px;min-width:min(100%,420px);flex:1}.alt-search input{font:inherit;min-width:0;padding:8px 10px;border:1px solid #b9c6d2;border-radius:8px}.alt-search-buttons{display:flex;gap:6px}.alt-search-hint{grid-column:1/-1}.scene-card.just-added{animation:scene-highlight 2.7s ease-out}@keyframes scene-highlight{0%,70%{box-shadow:0 0 0 4px #4c9a68;background:#eaf7ed}100%{box-shadow:0 0 0 0 transparent;background:#fff}}.total{font-weight:800;font-variant-numeric:tabular-nums}.modal{position:fixed;inset:0;z-index:30;background:#17203388;display:grid;place-items:center;padding:15px;overflow-y:auto}.modal-box{max-width:640px;width:100%;max-height:92vh;min-height:0;overflow-y:auto;background:white;border-radius:16px;padding:20px;box-shadow:var(--shadow)}.modal-head{display:flex;justify-content:space-between;align-items:center}.status{min-height:1.4em;color:var(--muted);margin:7px 0}.status.bad{color:var(--bad)}.status.good{color:var(--accent)}details.more{margin:14px 0;padding:10px;border:1px solid var(--line);border-radius:10px}details.more summary{cursor:pointer;font-weight:700}.toast{position:fixed;bottom:16px;left:50%;transform:translateX(-50%);z-index:40;background:#233047;color:white;border-radius:10px;padding:10px 14px;max-width:90vw}.editor-top{position:sticky;top:68px;z-index:5;background:#f5f3eef0;padding:8px 0}.empty{padding:20px;text-align:center;color:var(--muted)}@media(max-width:620px){header{position:static}.scene-card{grid-template-columns:1fr}.scene-thumb{width:100%;height:190px}.editor-top{position:static}}
</style></head><body><header><div class="brand"><div class="mark">✦</div><div><h1>Kreator filmów z podróży</h1><div class="sub">Twoje zdjęcia zostają na tym komputerze</div></div></div><button class="btn secondary" id="settingsBtn">⚙ Ustawienia</button></header>
<main><div id="notice" class="notice hidden"></div><div id="landing">
<section class="card"><div class="section-title"><div><h2>Ostatnie projekty</h2><div class="muted">Wróć do filmu dokładnie w miejscu, w którym skończyłeś.</div></div><button class="btn large" id="newBtn">＋ Nowy film</button></div><div id="recent" class="project-grid"><div class="empty">Wczytuję projekty…</div></div></section>
<section class="card hidden" id="newForm"><div class="section-title"><div><h2>Nowy film</h2><div class="muted">Wybierz folder. Oryginalne zdjęcia i muzyka są tylko do odczytu.</div></div><button class="btn ghost" id="cancelNew">Zamknij</button></div>
<div class="grid"><div class="field"><label>Folder ze zdjęciami</label><div class="row"><input id="sourcePath" placeholder="Wybierz folder lub wklej ścieżkę"><button class="btn secondary" id="pickSource">Wybierz…</button></div></div><div class="field"><label>Muzyka (opcjonalnie)</label><div class="row"><input id="musicPath" placeholder="Plik lub folder z muzyką"><button class="btn secondary" id="pickMusic">Wybierz…</button></div></div></div>
<div class="grid"><div class="field"><label for="projectName">Nazwa projektu (na liście)</label><input id="projectName" maxlength="120" placeholder="np. Wyjazd do Omanu"></div><div class="field"><label>Długość filmu</label><div class="row"><button class="choice" data-length="short">Krótki<br><span class="muted">~18–25 zdjęć / ~2 min</span></button><button class="choice selected" data-length="standard">Standardowy<br><span class="muted">~25–35 zdjęć / ~3 min</span></button><button class="choice" data-length="long">Długi<br><span class="muted">~45–55 zdjęć / ~5 min</span></button><button class="choice" data-length="custom">Własny<br><span class="muted">do 65 scen</span></button></div><div id="customScenes" class="grid hidden"><div class="field"><label for="minScenes">Minimum scen</label><input id="minScenes" type="number" min="1" max="65" value="25"></div><div class="field"><label for="maxScenes">Maksimum scen (do 65)</label><input id="maxScenes" type="number" min="1" max="65" value="35"></div></div></div></div>
<div class="grid"><div class="field"><label for="pace">Tempo pokazu</label><select id="pace"><option value="spokojne">Spokojne</option><option value="naturalne" selected>Naturalne</option><option value="dynamiczne">Dynamiczne</option></select></div><div class="field"><label for="ordering">Układ historii</label><select id="ordering"><option value="auto">Zaskocz mnie</option><option value="chronological">Chronologicznie</option><option value="thematic">Tematycznie</option><option value="person">Wokół wybranej osoby</option></select></div><div class="field"><label for="narratorMode">Kto opowiada (podmiot narracji)</label><select id="narratorMode"><option value="auto">Automatycznie · dopasuj do osób</option><option value="we">My · pierwsza osoba liczby mnogiej</option><option value="i">Ja · pierwsza osoba liczby pojedynczej</option><option value="impersonal">Bezosobowo / filmowo</option></select><div class="help">„Automatycznie” wybiera „my” dla co najmniej dwóch osób, „ja” dla jednej, a przy pustym polu „Kto był” — styl bezosobowy.</div></div><div class="field hidden" id="focusWrap"><label for="focusPerson">Kto jest bohaterem?</label><input id="focusPerson" maxlength="240" placeholder="np. babcia Ania, czerwony plecak"></div></div>
<div class="field"><label for="notes">Kilka słów o wyjeździe (opcjonalnie)</label><textarea id="notes" placeholder="Nazwy miejsc, osoby, zabawne sytuacje — zwykły tekst wystarczy."></textarea></div>
<div class="card" style="box-shadow:none"><h3>Tytuł i napisy końcowe</h3><div class="grid"><div class="field"><label for="filmTitle">Tytuł filmu na planszy początkowej (opcjonalnie)</label><input id="filmTitle" maxlength="120" placeholder="Puste pole = tytuł wybranej koncepcji"></div><div class="field"><label for="subtitle">Podtytuł (opcjonalnie)</label><input id="subtitle" maxlength="100" placeholder="np. Oman"></div><div class="field"><label for="year">Rok / dodatkowy podtytuł (opcjonalnie)</label><input id="year" maxlength="100" placeholder="np. 2026"></div></div><label class="row"><input id="includeCredits" type="checkbox" checked> Pokaż napisy końcowe</label><div id="creditsFields" class="grid"><div class="field"><label>Kto był</label><input id="creditPeople" maxlength="180" placeholder="np. Ania i Tomek, albo Ania"></div><div class="field"><label>Miejsca / wyprawa</label><input id="creditPlaces" maxlength="180"></div><div class="field"><label>Muzyka / inne</label><input id="creditOther" maxlength="180"></div></div></div>
<details class="more"><summary>Więcej ustawień</summary><div class="grid"><div class="field"><label>Styl przejść</label><select id="transitions"><option value="classic">Klasyczne przenikanie</option><option value="mixed" selected>Filmowe mieszane</option><option value="dynamic">Dynamiczne</option></select></div><div class="field"><label>Ruch kamery Ken Burns</label><select id="motion"><option value="soft">Delikatny</option><option value="standard" selected>Standardowy</option><option value="off">Wyłączony</option></select></div><div class="field"><label>Pionowe zdjęcia</label><select id="portrait"><option value="blur" selected>Rozmyte tło</option><option value="black">Czarne pasy</option></select></div><div class="field"><label>Styl napisów</label><select id="captionStyle"><option value="cinema" selected>Kinowe bez tła</option><option value="adaptive">Dopasowane do jasności</option><option value="box">Na ciemnym pasku</option></select></div><div class="field"><label>Głośność muzyki</label><select id="musicVolume"><option value="0.2">Cicho</option><option value="0.4" selected>Standardowo</option><option value="0.65">Głośniej</option></select></div></div></details>
<div class="row"><button class="btn large" id="createBtn">Utwórz projekt i przejdź dalej</button><button class="btn large hidden" id="saveProjectSettings">Zapisz ustawienia projektu</button></div><div class="status" id="createStatus"></div></section></div>
<section class="card hidden" id="workspace"><div class="section-title"><div><h2 id="projectHeading">Projekt</h2><div class="muted" id="projectMeta"></div></div><button class="btn secondary" id="homeBtn">← Ostatnie projekty</button></div><div id="busyNotice" class="notice hidden" role="status">Trwa generowanie filmu — edycja będzie dostępna po zakończeniu.</div><nav class="steps"><button type="button" class="step" data-step="1">1 · Zdjęcia i podstawy</button><button type="button" class="step" data-step="2">2 · Pomysł i scenariusz</button><button type="button" class="step" data-step="3">3 · Zrób film</button></nav>
<section id="step2"><div class="card" style="box-shadow:none"><div class="section-title"><h3>Analiza zdjęć i pomysły</h3><button class="btn secondary" id="backToSettings">← Zmień ustawienia projektu</button></div><div class="muted" id="scanSummary"></div><div class="progress-track"><div class="progress-bar" id="progressBar"></div></div><div class="status" id="taskStatus"></div><div class="row"><button class="btn large" id="prepareBtn">Przeanalizuj zdjęcia i zaproponuj pomysły</button><button class="btn secondary hidden" id="resumeAnalysisBtn">Wznów analizę</button></div></div>
<div class="notice hidden" id="selectionInfo"></div><div class="card" id="conceptPicker" style="box-shadow:none"><div class="section-title"><h3>Pomysły na opowieść</h3><button class="btn secondary" id="regenConcepts">Wygeneruj inne pomysły</button></div><div id="questions"></div><div id="concepts" class="concept-grid"></div><div class="row"><button class="btn" id="makeStory" disabled>Ułóż scenariusz</button><button class="btn ghost hidden" id="cancelConceptChange">Anuluj — wróć do obecnego scenariusza</button></div></div>
<div id="editor" class="card hidden"><div class="field"><label for="storyboardTitle">Tytuł filmu na planszy początkowej</label><input id="storyboardTitle" maxlength="140"></div><div class="editor-top row"><div><b id="activeConceptLabel"></b><div><b id="sceneCount">0 scen</b> · <span class="total" id="filmDuration">0:00</span> przewidywanego filmu</div></div><button class="btn secondary" id="backConcepts">Zmień koncepcję / wróć do pomysłów</button></div><div id="scenes"></div><div class="row"><button class="btn secondary" id="addPhoto">＋ Dodaj dowolne zdjęcie z folderu</button><button class="btn secondary" id="aiFeedback">Popraw przez AI</button></div><div id="photoPicker" class="hidden"></div><div id="feedbackBox" class="hidden"><p class="help">Opisz, co chcesz zmienić: AI może poprawić same podpisy, zmienić styl lub humor, dopisać podane fakty i nazwy miejsc, a także podmienić albo usunąć sceny. Jeśli chcesz zachować obecne zdjęcia i zmienić tylko teksty, napisz to wprost.</p><textarea id="feedbackText" class="feedback-prompt" rows="5" placeholder="Przykłady: Zachowaj zdjęcia, popraw tylko podpisy. · Dodaj więcej humoru i skróć teksty. · Dopisz fakt: nocowaliśmy w Sur."></textarea><div class="feedback-actions"><button class="btn" id="sendFeedback">Popraw scenariusz</button></div><div class="progress-track"><div class="progress-bar" id="feedbackBar"></div></div><div class="status" id="feedbackStatus" aria-live="polite"></div></div></div></section>
<section id="step3" class="hidden"><div class="card" style="box-shadow:none"><div class="section-title"><h3>Jakość filmu</h3><button class="btn secondary" id="backToEditor">← Wróć do edycji scenariusza i zdjęć</button></div><div class="row"><button class="choice selected" data-profile="draft">Szybki<br><span class="muted">Na telefon / WhatsApp · 1080p</span></button><button class="choice" data-profile="final">Pełna jakość<br><span class="muted">Na telewizor / YouTube · 1440p</span></button></div><p id="renderSummary"></p><button class="btn large" id="renderBtn">Generuj film MP4</button><div class="progress-track"><div class="progress-bar" id="renderBar"></div></div><div class="status" id="renderStatus"></div><div class="row"><button class="btn secondary hidden" id="openVideo">Otwórz film</button><a class="btn hidden" id="downloadVideo" download>Pobierz film na dysk</a></div></div></section>
</section></main>
<div class="modal hidden" id="settingsModal"><div class="modal-box"><div class="modal-head"><h2>Ustawienia</h2><button class="btn ghost" id="closeSettings">Zamknij</button></div><div class="field"><label for="apiKey">Klucz Gemini API</label><input id="apiKey" type="password" autocomplete="new-password" placeholder="Wklej klucz, aby zapisać lub zmienić"><div class="muted" id="keyStatus"></div><button class="btn ghost" id="clearKey">Usuń zapisany klucz</button></div><div class="field"><label>Model dla scenariusza i pomysłów</label><select id="mainModel"><option value="">Wybierz model…</option></select></div><div class="field"><label>Model do opisów zdjęć (Etap A)</label><select id="visionModel"><option value="">Taki sam jak model główny (zalecane: wybierz Flash Lite dla wyższego limitu)</option></select><div class="help">Modele Flash Lite mają zwykle wyższy dzienny limit zapytań. Możesz użyć ich tylko do opisu zdjęć.</div></div><div class="row"><button class="btn secondary" id="fetchModels">Pobierz dostępne modele</button><button class="btn" id="saveSettings">Zapisz ustawienia</button></div><div class="status" id="settingsStatus"></div></div></div>
<div class="toast hidden" id="toast"></div><div class="modal hidden" id="photoLightbox" role="dialog" aria-modal="true" aria-label="Podgląd zdjęcia"><div class="modal-box"><div class="modal-head"><h2 id="lightboxTitle">Zdjęcie</h2><button class="btn ghost" id="closeLightbox">Zamknij</button></div><img id="lightboxImage" alt="Powiększone zdjęcie" style="display:block;max-width:100%;max-height:62vh;margin:12px auto;object-fit:contain"><div class="row"><button class="btn secondary hidden" id="lightboxPrimaryAction"></button><button class="btn secondary hidden" id="lightboxSecondaryAction"></button><button class="btn secondary" id="openSystemPhoto">Otwórz w systemowej przeglądarce zdjęć</button></div></div></div>
<script>
const TOKEN=__TOKEN__;let project=null,selectedConcept=null,modelsJob=null,taskId=null,renderTaskId=null,selectedProfile='draft',allPhotos=[],sceneEditInFlight=false,step2Mode='concepts',conceptAnswerMap={},previousConceptId=null;const $=id=>document.getElementById(id);let toastTimer;
async function api(path,body=null,method=null){const response=await fetch(path,{method:method||(body?'POST':'GET'),headers:{'X-Creator-Token':TOKEN,...(body?{'Content-Type':'application/json'}:{})},body:body?JSON.stringify(body):undefined,cache:'no-store'});let result={};try{result=await response.json()}catch{}if(!response.ok){const error=new Error(result.error||'Nie udało się wykonać tej czynności.');error.status=response.status;throw error}return result}
function toast(text){$('toast').textContent=text;$('toast').classList.remove('hidden');clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').classList.add('hidden'),3000)}
function showNotice(text,action=false){$('notice').textContent=text;$('notice').classList.remove('hidden');if(action){const b=document.createElement('button');b.className='btn secondary';b.textContent='Otwórz Ustawienia';b.onclick=()=>$('settingsModal').classList.remove('hidden');$('notice').append(' ',b)}}
function humanError(e){const text=e.status===409?'Trwa generowanie filmu — edycja będzie dostępna po zakończeniu.':(e.message||'Wystąpił błąd.');if(text.includes('429')||text.toLowerCase().includes('limit'))showNotice(text,true);else showNotice(text);}
function setStep(n){if(n===3&&!project?.storyboard)return;document.querySelectorAll('.step').forEach(s=>s.classList.toggle('active',s.dataset.step===String(n)));$('newForm').classList.toggle('hidden',n!==1);$('step2').classList.toggle('hidden',n!==2);$('step3').classList.toggle('hidden',n!==3);}
function episodeLabel(n){const mod100=n%100,mod10=n%10;return n===1?'epizod':mod10>=2&&mod10<=4&&!(mod100>=12&&mod100<=14)?'epizody':'epizodów'}
function stageLabel(stage){return ({scanned:'Zeskanowany',described:'Zdjęcia opisane',concepts:'Pomysły gotowe',storyboard:'Scenariusz gotowy',film:'Film gotowy'})[stage]||'Nowy projekt'}function updateDownloadLink(){if(project)$('downloadVideo').href='/api/projects/'+encodeURIComponent(project.project_id)+'/download?profile='+encodeURIComponent(selectedProfile)}
function normalizeModelName(name){return String(name||'').trim().replace(/^models\//,'')}const MUSIC_LEVELS=[0.2,0.4,0.65];function normalizeMusicVolume(value){const n=Number(value);if(!Number.isFinite(n)||n<=0)return 0.4;return MUSIC_LEVELS.reduce((best,level)=>Math.abs(level-n)<Math.abs(best-n)?level:best,MUSIC_LEVELS[0])}const SAME_MODEL_LABEL='Taki sam jak model główny (zalecane: wybierz Flash Lite dla wyższego limitu)';function populateModelSelects(currentMain,currentVision,models=[]){const canonicalMain=normalizeModelName(currentMain),canonicalVision=normalizeModelName(currentVision);const prepare=(id,current,items,isVision)=>{const select=$(id);select.replaceChildren();const first=document.createElement('option');first.value='';first.textContent=isVision?SAME_MODEL_LABEL:'Wybierz model…';select.append(first);const normalized=(items||[]).map(m=>({name:normalizeModelName(m.name),display_name:m.display_name})).filter(m=>m.name);const found=new Set(normalized.map(m=>m.name));if(current&&!found.has(current)){const saved=document.createElement('option');saved.value=current;saved.textContent=`${current} (aktualnie w config.yaml)`;select.append(saved)}for(const model of normalized){if(select.querySelector(`option[value="${CSS.escape(model.name)}"]`))continue;const option=document.createElement('option');option.value=model.name;option.textContent=model.display_name?`${model.name} · ${model.display_name}`:model.name;select.append(option)}select.value=current||''};prepare('mainModel',canonicalMain,models,false);prepare('visionModel',canonicalVision,models,true)}
function syncActions(){if(!project)return;const hasConcepts=!!(project.concepts&&Array.isArray(project.concepts.concepts)&&project.concepts.concepts.length);const completed=Number(project.vision_completed_count||0),pending=Number(project.vision_pending_count||0);const resumeNeeded=completed>0&&pending>0;const analysisComplete=pending===0&&completed>=Number(project.selected_count||0);const busy=!!project.busy||sceneEditInFlight;$('prepareBtn').classList.toggle('hidden',hasConcepts||resumeNeeded);$('resumeAnalysisBtn').classList.toggle('hidden',hasConcepts||!resumeNeeded);$('prepareBtn').textContent=pending===0&&completed>0?'Przygotuj pomysły na opowieść':'Przeanalizuj zdjęcia i zaproponuj pomysły';$('resumeAnalysisBtn').textContent=`Wznów analizę (zostało ${pending} zdjęć)`;$('regenConcepts').classList.toggle('hidden',!hasConcepts||!analysisComplete);$('makeStory').disabled=!(hasConcepts&&analysisComplete&&selectedConcept!==null)||busy;document.querySelector('[data-step="1"]').disabled=busy;document.querySelector('[data-step="3"]').disabled=!project.storyboard||busy;document.querySelector('[data-step="2"]').disabled=busy;$('busyNotice').classList.toggle('hidden',!busy);document.querySelectorAll('#newForm input,#newForm select,#newForm textarea,#newForm button').forEach(el=>{el.disabled=busy||(['sourcePath','pickSource'].includes(el.id)&&!!project)});document.querySelectorAll('#editor input,#editor textarea,#editor button,#conceptPicker button').forEach(el=>{el.disabled=busy||el.dataset.conflictDisabled==='true'});$('makeStory').disabled=!(hasConcepts&&analysisComplete&&selectedConcept!==null)||busy;['prepareBtn','resumeAnalysisBtn','regenConcepts'].forEach(id=>$(id).disabled=busy);$('renderBtn').disabled=busy;if(busy)$('busyNotice').textContent='Trwa generowanie filmu — edycja będzie dostępna po zakończeniu.';if(completed>0&&pending>0)$('taskStatus').textContent=`Zapisano bezpiecznie ${completed} z ${completed+pending} opisów zdjęć. Możesz wznowić analizę — gotowe opisy nie będą pobierane ponownie.`}
async function refreshProjects(){const r=await api('/api/projects',null,'GET');const root=$('recent');root.replaceChildren();if(!r.projects.length){root.innerHTML='<div class="empty">Nie ma jeszcze projektów. Kliknij „Nowy film”, aby zacząć.</div>';return}for(const p of r.projects){const c=document.createElement('button');c.className='project-card';c.type='button';const img=document.createElement('img');img.className='project-cover';if(p.cover_url)setImage(img,p.cover_url);img.alt='';const title=document.createElement('div');title.className='project-title';title.textContent=p.title;const meta=document.createElement('div');meta.className='muted';meta.textContent=`${p.photo_count} zdjęć · ${stageLabel(p.stage)}`;c.append(img,title,meta);c.onclick=()=>openProject(p.project_id);root.append(c)}}
function normalizeQuestionText(text){return String(text||'').trim().replace(/\s+/g,' ').toLocaleLowerCase('pl')}function currentQuestionAnswerMap(){const map={...(project?.state?.answers_by_question||{})};document.querySelectorAll('#questions input[data-question-key]').forEach(input=>{const key=input.dataset.questionKey,value=input.value.trim();if(value)map[key]=value;else delete map[key]});return map}function legacyQuestionAnswerMap(doc,answers){const map={},lines=String(answers||'').split('\n');(doc?.questions||[]).forEach((question,index)=>{const key=normalizeQuestionText(question),value=(lines[index]||'').trim();if(key&&value)map[key]=value});return map}function questionAnswerText(){return [...document.querySelectorAll('#questions input[data-question]')].map(input=>{const answer=input.value.trim();return answer?`${input.dataset.question}: ${answer}`:''}).filter(Boolean).join('\n')}function formState(){return {project_name:$('projectName').value.trim(),title:$('filmTitle').value.trim(),source_dir:$('sourcePath').value.trim(),music_path:$('musicPath').value.trim(),notes:$('notes').value,answers:questionAnswerText(),answers_by_question:currentQuestionAnswerMap(),selected_concept:selectedConcept,subtitle:$('subtitle').value.trim(),year:$('year').value.trim(),pace:$('pace').value,ordering_mode:$('ordering').value,focus_person:$('focusPerson').value.trim(),narrator_mode:$('narratorMode').value,duration_preset:document.querySelector('[data-length].selected')?.dataset.length||'standard',min_scenes:Number($('minScenes').value),max_scenes:Number($('maxScenes').value),include_credits:$('includeCredits').checked,credit_people:$('creditPeople').value.trim(),credit_places:$('creditPlaces').value.trim(),credit_other:$('creditOther').value.trim(),transitions:$('transitions').value,motion:$('motion').value,portrait_background:$('portrait').value,caption_style:$('captionStyle').value,music_volume:normalizeMusicVolume($('musicVolume').value)}}
function applyState(s){$('projectHeading').textContent=s.project_name||project.title; $('pace').value=s.pace||'naturalne';$('ordering').value=s.ordering_mode||'auto';$('focusPerson').value=s.focus_person||'';$('narratorMode').value=s.narrator_mode||'auto';$('focusWrap').classList.toggle('hidden',$('ordering').value!=='person');$('notes').value=s.notes||'';$('sourcePath').value=s.source_dir||'';$('musicPath').value=s.music_path||'';$('projectName').value=s.project_name||project.title||'';$('filmTitle').value=s.title||'';$('subtitle').value=s.subtitle||'';$('year').value=s.year||'';$('includeCredits').checked=s.include_credits!==false;$('creditsFields').classList.toggle('hidden',!$('includeCredits').checked);$('creditPeople').value=s.credit_people||'';$('creditPlaces').value=s.credit_places||'';$('creditOther').value=s.credit_other||'';$('minScenes').value=s.min_scenes||25;$('maxScenes').value=s.max_scenes||35;$('transitions').value=s.transitions||'mixed';$('motion').value=s.motion||'standard';$('portrait').value=s.portrait_background||'blur';$('captionStyle').value=s.caption_style||'cinema';$('musicVolume').value=String(normalizeMusicVolume(s.music_volume??0.4));document.querySelectorAll('[data-length]').forEach(b=>b.classList.toggle('selected',b.dataset.length===(s.duration_preset||'standard')));updateCustomScenes()}
async function openProject(id){try{project=await api('/api/project/'+encodeURIComponent(id),null,'GET');$('landing').classList.add('hidden');$('workspace').classList.remove('hidden');$('workspace').insertBefore($('newForm'),$('step2'));$('createBtn').classList.add('hidden');$('saveProjectSettings').classList.remove('hidden');$('sourcePath').disabled=true;$('pickSource').disabled=true;applyState(project.state||{});$('projectHeading').textContent=project.title;$('projectMeta').textContent=`${project.photo_count} zdjęć · ${project.episode_count} ${episodeLabel(project.episode_count)}`;$('scanSummary').textContent=`Znaleziono ${project.photo_count} zdjęć; wybrano ${project.selected_count} reprezentacji do analizy AI.`;syncActions();if(project.photo_count>150){$('selectionInfo').textContent=`Znaleziono ${project.photo_count} zdjęć — automatycznie wybrano ${project.selected_count} najlepszych reprezentacji do analizy AI, pozostałe ${Math.max(0,project.photo_count-project.selected_count)} ujęć jest dostępne jako alternatywy.`;$('selectionInfo').classList.remove('hidden')}else $('selectionInfo').classList.add('hidden');if(project.concepts)renderConcepts(project.concepts);syncActions();if(project.storyboard)renderEditor(project.storyboard);setStep2Mode(project.storyboard?'editor':'concepts');document.querySelector('[data-step="3"]').disabled=!project.storyboard;document.querySelector('[data-step="2"]').disabled=false;if(project.stage==='film'){setStep(3);$('renderStatus').textContent='Film jest gotowy.';$('openVideo').classList.remove('hidden');$('downloadVideo').classList.remove('hidden');updateDownloadLink()}else if(project.stage==='storyboard'){setStep(2);$('editor').classList.remove('hidden')}else setStep(2)}catch(e){humanError(e)}}
async function pick(mode,inputId){try{const r=await api('/api/dialog',{mode});pollJob(r.job_id,j=>{if(j.status==='done'&&j.result?.path){$(inputId).value=j.result.path;if(mode==='folder')$('projectName').value=$('projectName').value||j.result.name||''}else if(j.status==='error')toast(j.message)})}catch(e){toast('Wpisz ścieżkę ręcznie, jeśli okno wyboru nie zadziała: '+e.message)}}
function pollJob(id,callback){let stopped=false;const run=async()=>{if(stopped)return;try{const j=await api('/api/jobs/'+encodeURIComponent(id),null,'GET');callback(j);if(j.status==='done'||j.status==='error')return;setTimeout(run,700)}catch(e){toast(e.message)}};run();return()=>stopped=true}
$('newBtn').onclick=()=>{$('createBtn').classList.remove('hidden');$('saveProjectSettings').classList.add('hidden');$('sourcePath').disabled=false;$('pickSource').disabled=false;$('newForm').classList.remove('hidden');$('newForm').querySelector('h2').textContent='Nowy film';$('sourcePath').value='';$('musicPath').value='';$('projectName').value='';$('filmTitle').value='';$('notes').value='';$('subtitle').value='';$('year').value='';$('creditPeople').value='';$('creditPlaces').value='';$('creditOther').value='';$('includeCredits').checked=true;$('includeCredits').dispatchEvent(new Event('change'));$('pace').value='naturalne';$('focusPerson').value='';$('narratorMode').value='auto';$('ordering').value='auto';$('ordering').dispatchEvent(new Event('change'));$('transitions').value='mixed';$('motion').value='standard';$('portrait').value='blur';$('captionStyle').value='cinema';$('musicVolume').value='0.4';$('minScenes').value=25;$('maxScenes').value=35;document.querySelectorAll('[data-length]').forEach(x=>x.classList.toggle('selected',x.dataset.length==='standard'));updateCustomScenes();$('sourcePath').focus()};$('cancelNew').onclick=()=>{if(project){setStep(2)}else $('newForm').classList.add('hidden')};$('pickSource').onclick=()=>pick('folder','sourcePath');$('pickMusic').onclick=()=>pick('music','musicPath');$('ordering').onchange=()=>$('focusWrap').classList.toggle('hidden',$('ordering').value!=='person');$('includeCredits').onchange=()=>$('creditsFields').classList.toggle('hidden',!$('includeCredits').checked);
function updateCustomScenes(){const custom=document.querySelector('[data-length].selected')?.dataset.length==='custom';$('customScenes').classList.toggle('hidden',!custom)}document.querySelectorAll('[data-length]').forEach(b=>b.onclick=()=>{document.querySelectorAll('[data-length]').forEach(x=>x.classList.remove('selected'));b.classList.add('selected');const p={short:[18,25],standard:[25,35],long:[45,55]}[b.dataset.length];if(p){$('minScenes').value=p[0];$('maxScenes').value=p[1]}updateCustomScenes()});$('minScenes').onchange=()=>{if(Number($('minScenes').value)>65)$('minScenes').value=65};$('maxScenes').onchange=()=>{if(Number($('maxScenes').value)>65)$('maxScenes').value=65};
async function saveState(){if(!project)return;try{const r=await api('/api/project/'+encodeURIComponent(project.project_id)+'/state',formState());project.state=r.state;return r.state}catch(e){toast(e.message);throw e}}
async function persistProjectSettings(){try{const changes=formState();changes.source_dir=project.state.source_dir;const saved=await api('/api/project/'+encodeURIComponent(project.project_id)+'/state',changes);project.state=saved.state;project.title=saved.state.project_name||project.title;$('projectHeading').textContent=project.title;$('createStatus').textContent='Ustawienia zapisane. Opisy zdjęć pozostają gotowe — nie będą analizowane ponownie.';toast('Ustawienia projektu zapisane');return true}catch(e){humanError(e);return false}}
document.querySelectorAll('.step').forEach(button=>button.onclick=async()=>{const next=Number(button.dataset.step);if(next!==1&&project&&!$('newForm').classList.contains('hidden')){if(!await persistProjectSettings())return}setStep(next)});$('backToSettings').onclick=()=>setStep(1);$('backToEditor').onclick=()=>setStep(2);$('saveProjectSettings').onclick=async()=>{if(await persistProjectSettings())setStep(2)};
$('createBtn').onclick=async()=>{const state=formState();if(!state.source_dir){$('createStatus').textContent='Wybierz folder ze zdjęciami lub wpisz jego ścieżkę.';return}if(state.min_scenes>state.max_scenes||state.max_scenes>65){$('createStatus').textContent='Zakres scen musi mieścić się w limicie 65.';return}try{$('createBtn').disabled=true;$('createStatus').textContent='Tworzę projekt i skanuję zdjęcia…';const r=await api('/api/projects',state);project={project_id:r.project_id,title:state.project_name,state,busy:true};$('landing').classList.add('hidden');$('workspace').classList.remove('hidden');$('projectHeading').textContent=state.project_name;$('projectMeta').textContent='Przygotowuję bezpieczny, lokalny skan zdjęć…';setStep(2);syncActions();pollJob(r.job_id,async j=>{$('taskStatus').textContent=j.message||'Skanowanie…';$('progressBar').style.width=(j.progress||0)+'%';if(j.status==='done'){await openProject(r.project_id);$('taskStatus').textContent='Skan zakończony. Oryginały pozostały bez zmian.';$('progressBar').style.width='100%';$('createBtn').disabled=false;await refreshProjects()}if(j.status==='error'){humanError({message:j.message});$('createStatus').textContent=j.message;$('createBtn').disabled=false}})}catch(e){humanError(e);$('createStatus').textContent=e.message;$('createBtn').disabled=false}};
async function refreshProject(){if(project)project=await api('/api/project/'+encodeURIComponent(project.project_id),null,'GET')}
function showTaskButton(button,id,label){
 const isRender=button.id==='renderBtn',isFeedback=button.id==='sendFeedback';
 const status=isRender?$('renderStatus'):isFeedback?$('feedbackStatus'):$('taskStatus');
 const bar=isRender?$('renderBar'):isFeedback?$('feedbackBar'):$('progressBar');
 button.disabled=true;if(isFeedback)bar.classList.add('indeterminate');status.textContent=label;
 pollJob(id,async j=>{
  status.textContent=j.message||label;bar.style.width=(j.progress||0)+'%';
  if(j.status==='done'){
   button.disabled=false;bar.classList.remove('indeterminate');bar.style.width='100%';
   await refreshProject();syncActions();
   if(button.id==='regenConcepts'){
    project.state.selected_concept=null;
    renderConcepts(project.concepts,{resetSelection:true,answerMap:conceptAnswerMap});
    setStep2Mode('concepts');
   }else if(button.id==='makeStory'){
    if(project.concepts)renderConcepts(project.concepts);
    if(project.storyboard)renderEditor(project.storyboard);
    setStep2Mode(project.storyboard?'editor':'concepts');
   }else{
    if(project.storyboard)renderEditor(project.storyboard);
    if(project.concepts)renderConcepts(project.concepts);
    if(project.storyboard&&step2Mode==='editor')setStep2Mode('editor');
   }
   if(isRender){$('openVideo').classList.remove('hidden');$('downloadVideo').classList.remove('hidden');updateDownloadLink();status.textContent='Film gotowy. Możesz go odtworzyć albo pobrać na dysk.'}
   else if(isFeedback){status.textContent='Poprawiony scenariusz zapisano. Możesz wysłać kolejną poprawkę.'}
   toast('Gotowe');
  }
  if(j.status==='error'){
   button.disabled=false;bar.classList.remove('indeterminate');await refreshProject();syncActions();
   if(button.id==='prepareBtn'||button.id==='resumeAnalysisBtn'){
    if(j.phase==='describe'){const total=Number(j.total||project.selected_count||0),completed=Number(j.completed||project.vision_completed_count||0),remaining=Math.max(0,total-completed);if(remaining>0){$('resumeAnalysisBtn').classList.remove('hidden');$('resumeAnalysisBtn').textContent=`Wznów analizę (zostało ${remaining} zdjęć)`;status.textContent=`${j.message} Bezpiecznie zapisano ${completed} z ${total} opisów; zostało ${remaining}.`}else status.textContent=j.message}
    else status.textContent=j.message;
   }else{humanError({message:j.message});status.textContent=j.message}
  }
 });
}
async function startTask(endpoint,button,label,body={}){try{const r=await api('/api/project/'+encodeURIComponent(project.project_id)+endpoint,body);project.busy=true;syncActions();showTaskButton(button,r.job_id,label)}catch(e){humanError(e)}}
function prepareStory(button){setStep2Mode('concepts');startTask('/prepare',button,'Analizuję wybrane zdjęcia i przygotowuję pomysły…')}$('prepareBtn').onclick=()=>prepareStory($('prepareBtn'));$('resumeAnalysisBtn').onclick=()=>prepareStory($('resumeAnalysisBtn'));$('regenConcepts').onclick=async()=>{conceptAnswerMap=currentQuestionAnswerMap();selectedConcept=null;project.state.selected_concept=null;setStep2Mode('concepts');try{await saveState();await startTask('/concepts',$('regenConcepts'),'Przygotowuję inne pomysły…',{force:true,ordering_mode:$('ordering').value,focus_person:$('focusPerson').value,narrator_mode:$('narratorMode').value,participants:$('creditPeople').value.trim()})}catch(e){humanError(e)}};
function renderConcepts(doc,{resetSelection=false,answerMap=null}={}){
 const choices=Array.isArray(doc?.concepts)?doc.concepts:[];
 if(resetSelection)project.state.selected_concept=null;
 const savedSelection=resetSelection?null:project?.state?.selected_concept;
 selectedConcept=choices.some(c=>c.id===savedSelection)?savedSelection:null;
 project.state.selected_concept=selectedConcept;
 $('regenConcepts').classList.toggle('hidden',!choices.length);
 $('concepts').replaceChildren();
 choices.forEach(c=>{
  const card=document.createElement('button');card.className='concept-card'+(selectedConcept===c.id?' selected':'');
  card.innerHTML=`<b>${c.id}. ${esc(c.working_title)}</b><p class="muted">${esc(c.narrative_approach)}</p>`;
  card.onclick=()=>{selectedConcept=c.id;project.state.selected_concept=c.id;document.querySelectorAll('.concept-card').forEach(x=>x.classList.remove('selected'));card.classList.add('selected');syncActions();saveState()};
  $('concepts').append(card);
 });
 const inheritedMap=project?.state?.answers_by_question;
 const answers=answerMap||((inheritedMap&&typeof inheritedMap==='object')?inheritedMap:legacyQuestionAnswerMap(doc,project?.state?.answers));
 project.state.answers_by_question={...answers};
 $('questions').replaceChildren();
 (doc?.questions||[]).forEach(question=>{
  const q=String(question),key=normalizeQuestionText(q),field=document.createElement('div');field.className='field';
  const label=document.createElement('label');label.textContent=q;
  const input=document.createElement('input');input.dataset.answer='';input.dataset.question=q;input.dataset.questionKey=key;input.maxLength=400;
  input.value=answers[key]||'';input.placeholder='Twoja odpowiedź (opcjonalnie)';
  field.append(label,input);$('questions').append(field);
 });
 syncActions();
}
function setStep2Mode(mode){
 step2Mode=mode==='editor'&&project?.storyboard?'editor':'concepts';
 const editing=step2Mode==='editor';
 $('conceptPicker').classList.toggle('hidden',editing);
 $('editor').classList.toggle('hidden',!editing);
 $('cancelConceptChange').classList.toggle('hidden',editing||!project?.storyboard);
 const conceptId=project?.storyboard?.concept_id??project?.state?.selected_concept;
 const concept=project?.concepts?.concepts?.find(item=>item.id===conceptId),conceptTitle=project?.storyboard?.concept_title||concept?.working_title;
 $('activeConceptLabel').textContent=conceptTitle?`Aktywna koncepcja ${conceptId}: ${conceptTitle}`:(conceptId?`Aktywna koncepcja ${conceptId}`:'Gotowy scenariusz');
}
function esc(s){const d=document.createElement('div');d.textContent=s??'';return d.innerHTML}function setImage(img,url){img.loading='lazy';img.src=url}
$('makeStory').onclick=async()=>{if(selectedConcept===null){toast('Wybierz jedną z koncepcji.');return}if(project.storyboard&&!window.confirm('Masz już ułożony scenariusz — czy zastąpić go nowym?'))return;const answers=questionAnswerText();conceptAnswerMap=currentQuestionAnswerMap();project.state.answers=answers;project.state.answers_by_question=conceptAnswerMap;project.state.selected_concept=selectedConcept;setStep2Mode('concepts');try{await saveState();await startTask('/storyboard',$('makeStory'),'Układam scenariusz…',{concept:selectedConcept,answers,pace:$('pace').value,ordering_mode:$('ordering').value,focus_person:$('focusPerson').value,narrator_mode:$('narratorMode').value,participants:$('creditPeople').value.trim(),min_scenes:Number($('minScenes').value),max_scenes:Number($('maxScenes').value),title:$('filmTitle').value.trim()||$('storyboardTitle').value,force:true})}catch(e){humanError(e)}};
$('storyboardTitle').onchange=()=>editScene({action:'title',title:$('storyboardTitle').value.trim()});

function renderEditor(storyboard){if(!storyboard?.scenes)return;if(step2Mode==='editor')$('editor').classList.remove('hidden');$('storyboardTitle').value=storyboard.title||project.state.title||'';$('scenes').replaceChildren();let total=0;storyboard.scenes.forEach((scene,i)=>{total+=Number(scene.duration_s)||0;const card=document.createElement('article');card.className='scene-card';card.dataset.sceneIndex=String(i);const img=document.createElement('img');img.className='scene-thumb';setImage(img,'/api/projects/'+encodeURIComponent(project.project_id)+'/preview/'+encodeURIComponent(scene.photo_id));img.alt='Zdjęcie sceny '+(i+1);img.title='Kliknij, aby powiększyć zdjęcie';img.style.cursor='zoom-in';img.onclick=()=>openLightbox(scene.photo_id,i+1);const body=document.createElement('div');const title=document.createElement('b');title.textContent=`Scena ${i+1}`;const label=document.createElement('div');label.className='muted';label.textContent=allPhotos.find(p=>p.photo_id===scene.photo_id)?.relative_path||scene.photo_id;const caption=document.createElement('textarea');caption.className='scene-caption';caption.value=scene.caption||'';caption.placeholder='Pusty podpis = wizualny oddech';caption.onchange=()=>editScene({action:'update',index:i,caption:caption.value});const time=document.createElement('input');time.className='scene-time';time.type='number';time.min='2';time.max='12';time.step='.5';time.value=scene.duration_s;time.onchange=()=>editScene({action:'update',index:i,duration_s:Number(time.value)});const actions=document.createElement('div');actions.className='scene-actions';[['↑','move-up'],['↓','move-down'],['Inne ujęcia z tego momentu','alternatives'],['Usuń','delete']].forEach(([text,action])=>{const b=document.createElement('button');b.className='btn secondary';b.textContent=text;b.onclick=()=>{if(action==='alternatives')showAlternatives(i,scene.photo_id);else if(action==='delete'){const prompt=`Czy na pewno usunąć Scenę ${i+1}? Wskazówka: zamiast usuwać, możesz też podmienić zdjęcie na inne ujęcie z tego momentu albo wyczyścić sam podpis, żeby zostawić kadr jako oddech wizualny.`;if(window.confirm(prompt))editScene({action,index:i})}else editScene({action,index:i})};actions.append(b)});body.append(title,label,caption,time,actions);card.append(img,body);$('scenes').append(card)});$('sceneCount').textContent=`${storyboard.scenes.length} scen`;const estimated=total+(project.state.include_credits?29:5)-storyboard.scenes.length;$('filmDuration').textContent=fmt(estimated);$('renderSummary').textContent=`${storyboard.scenes.length} scen · ok. ${fmt(estimated)} · muzyka ${project.state.music_path?'dodana':'brak'} · napisy końcowe ${project.state.include_credits?'włączone':'wyłączone'}`;}

function fmt(s){const n=Math.max(0,Math.round(s));return `${Math.floor(n/60)}:${String(n%60).padStart(2,'0')}`}
async function editScene(operation){if(sceneEditInFlight){toast('Trwa zapisywanie poprzedniej zmiany sceny. Spróbuj ponownie za chwilę.');return null}sceneEditInFlight=true;syncActions();try{const r=await api('/api/project/'+encodeURIComponent(project.project_id)+'/scene',operation);project.storyboard=r.storyboard;renderEditor(project.storyboard);return r}catch(e){humanError(e);toast(`Nie udało się zapisać zmiany: ${e.message||'błąd walidacji'}`);return null}finally{sceneEditInFlight=false;syncActions()}}
function sceneNumberForPhoto(photoId,exceptIndex=-1){const index=project?.storyboard?.scenes?.findIndex((scene,i)=>i!==exceptIndex&&scene.photo_id===photoId)??-1;return index>=0?index+1:null}
function insertBelowLabel(index){return `Wstaw poniżej (po scenie ${index+1})`}async function replaceAlternative(photo,index,fromLightbox=false){const used=sceneNumberForPhoto(photo.photo_id,index);if(used){toast(`To zdjęcie jest już użyte w Scenie ${used}.`);return}if(fromLightbox)closePhotoLightbox();const oldCard=$('scenes').querySelector(`[data-scene-index="${index}"]`);const keepPanel=!!oldCard?.querySelector('.alt-panel');const anchorTop=oldCard?.getBoundingClientRect().top??null;const result=await editScene({action:'replace',index,photo_id:photo.photo_id});if(!result)return;if(keepPanel)await showAlternatives(index,photo.photo_id);const newCard=$('scenes').querySelector(`[data-scene-index="${index}"]`);if(anchorTop!==null&&newCard){const delta=newCard.getBoundingClientRect().top-anchorTop;if(delta)window.scrollBy({top:delta,behavior:'auto'})}}
function makeAlternativeCard(photo,index,kind){const item=document.createElement('div');item.className=`alt ${kind}`;const used=sceneNumberForPhoto(photo.photo_id,index);const img=document.createElement('img');setImage(img,photo.thumb_url);img.alt=photo.relative_path;img.title='Kliknij, aby powiększyć';img.onclick=event=>{event.preventDefault();event.stopPropagation();const actions=used?{primary:{label:`Już w Scenie ${used}`,disabled:true}}:{primary:{label:'Podmień to zdjęcie',run:()=>replaceAlternative(photo,index,true)},secondary:{label:insertBelowLabel(index),run:()=>addPhotoToStoryboard(photo,index)}};openLightbox(photo.photo_id,photo.relative_path,actions)};const label=document.createElement('div');label.textContent=photo.relative_path;item.append(img,label);if(used){const badge=document.createElement('span');badge.className='alt-badge';badge.textContent=`Już w Scenie ${used}`;item.append(badge)}const replace=document.createElement('button');replace.className='btn secondary';replace.textContent='Podmień to zdjęcie';replace.disabled=!!used;replace.dataset.conflictDisabled=used?'true':'false';replace.title=used?`Zdjęcie jest już w Scenie ${used}`:'';replace.onclick=event=>{event.preventDefault();event.stopPropagation();replaceAlternative(photo,index)};const add=document.createElement('button');add.className='btn secondary';add.textContent=insertBelowLabel(index);add.disabled=!!used;add.dataset.conflictDisabled=used?'true':'false';add.title=used?`Zdjęcie jest już w Scenie ${used}`:'';add.onclick=event=>{event.preventDefault();event.stopPropagation();addPhotoToStoryboard(photo,index)};item.append(replace,add);return item}
function appendAlternativeGroup(panel,title,items,kind,index,basePhotoId=null){
 const group=document.createElement('section');group.className=`alt-group ${kind}`;
 const heading=document.createElement('div');heading.className=kind==='similar'?'alt-group-head':'';
 const titleNode=document.createElement('h4');titleNode.textContent=title;heading.append(titleNode);
 if(kind!=='similar'){
  group.append(heading);
  if(!items?.length){const empty=document.createElement('div');empty.className='muted';empty.textContent='Brak innych zdjęć z tego samego momentu.';group.append(empty)}
  else{const grid=document.createElement('div');grid.className='alt-grid';items.forEach(photo=>grid.append(makeAlternativeCard(photo,index,kind)));group.append(grid)}
  panel.append(group);return;
 }
 const search=document.createElement('div');search.className='alt-search';
 const input=document.createElement('input');input.type='search';input.maxLength=200;input.placeholder='Słowo lub hasło, np. wielbłąd, plaża, kawa, różowe auto';input.setAttribute('aria-label','Szukaj podobnych zdjęć po słowie lub haśle');
 const buttons=document.createElement('div');buttons.className='alt-search-buttons';
 const searchButton=document.createElement('button');searchButton.type='button';searchButton.className='btn secondary';searchButton.textContent='Szukaj';
 const clearButton=document.createElement('button');clearButton.type='button';clearButton.className='btn ghost';clearButton.textContent='Wyczyść';
 const hint=document.createElement('div');hint.className='muted alt-search-hint';hint.textContent='Opcjonalnie wpisz słowo lub hasło (np. wielbłąd, plaża, kawa, różowe auto) — zostaw puste dla dopasowania automatycznego';
 buttons.append(searchButton,clearButton);search.append(input,buttons,hint);heading.append(search);group.append(heading);
 const results=document.createElement('div');results.className='alt-results';group.append(results);
 const renderResults=photos=>{results.replaceChildren();if(!photos?.length){const empty=document.createElement('div');empty.className='muted';empty.textContent=input.value.trim()?'Nie znaleziono zdjęć pasujących do hasła.':'Brak podobnych kadrów na podstawie lokalnych opisów.';results.append(empty);return}const grid=document.createElement('div');grid.className='alt-grid';photos.forEach(photo=>grid.append(makeAlternativeCard(photo,index,kind)));results.append(grid)};
 const runSearch=async value=>{searchButton.disabled=true;clearButton.disabled=true;try{const endpoint='/api/project/'+encodeURIComponent(project.project_id)+'/alternatives/'+encodeURIComponent(basePhotoId);const suffix=value.trim()?'?query='+encodeURIComponent(value.trim()):'';const response=await api(endpoint+suffix,null,'GET');renderResults(response.similar_photos||[])}catch(error){humanError(error);toast(`Nie udało się wyszukać zdjęć: ${error.message||'błąd serwera'}`)}finally{searchButton.disabled=false;clearButton.disabled=false}};
 searchButton.onclick=()=>runSearch(input.value);input.onkeydown=event=>{if(event.key==='Enter'){event.preventDefault();runSearch(input.value)}};clearButton.onclick=()=>{input.value='';runSearch('')};renderResults(items);panel.append(group);
}
async function showAlternatives(index,photoId){const card=$('scenes').querySelector(`[data-scene-index="${index}"]`);const existing=card?.querySelector('.alt-panel');if(existing){existing.remove();return}try{const r=await api('/api/project/'+encodeURIComponent(project.project_id)+'/alternatives/'+encodeURIComponent(photoId),null,'GET');const panel=document.createElement('section');panel.className='alt-panel';panel.setAttribute('aria-label','Inne ujęcia');const head=document.createElement('div');head.className='alt-panel-head';const copy=document.createElement('div');const title=document.createElement('h3');title.textContent='Inne ujęcia';const legend=document.createElement('div');legend.className='alt-legend';legend.innerHTML='<span><i class="legend-dot same"></i> Ten sam moment</span><span><i class="legend-dot similar"></i> Podobny temat / kadr</span>';copy.append(title,legend);const close=document.createElement('button');close.className='btn ghost';close.type='button';close.textContent='Zamknij alternatywy';close.onclick=event=>{event.preventDefault();event.stopPropagation();panel.remove()};head.append(copy,close);panel.append(head);appendAlternativeGroup(panel,'Ten sam moment',r.photos||[],'same',index);appendAlternativeGroup(panel,'Podobny temat / kadr',r.similar_photos||[],'similar',index,photoId);card?.append(panel)}catch(error){humanError(error);toast(`Nie udało się wczytać alternatyw: ${error.message||'błąd serwera'}`)}}
async function addPhotoToStoryboard(photo,afterIndex=null){const used=sceneNumberForPhoto(photo.photo_id);if(used){toast(`To zdjęcie jest już użyte w Scenie ${used}.`);return null}const newIndex=afterIndex===null?project.storyboard.scenes.length:afterIndex+1;const result=await editScene({action:'add',photo_id:photo.photo_id,index:afterIndex,caption:''});if(!result)return;$('photoPicker').classList.add('hidden');$('photoPicker').replaceChildren();closePhotoLightbox();toast(`Dodano zdjęcie jako Scena ${newIndex+1} (bez napisu — oddech wizualny)`);highlightScene(newIndex)}
function highlightScene(index){requestAnimationFrame(()=>{const target=$('scenes').querySelector(`[data-scene-index="${index}"]`);if(!target)return;target.scrollIntoView({behavior:'smooth',block:'center'});target.classList.add('just-added');setTimeout(()=>target.classList.remove('just-added'),2700)})}
function makePickerCard(photo){const item=document.createElement('div');item.className='alt';const used=sceneNumberForPhoto(photo.photo_id);const img=document.createElement('img');setImage(img,photo.thumb_url);img.alt=photo.relative_path;img.title='Kliknij, aby powiększyć';img.onclick=event=>{event.preventDefault();event.stopPropagation();openLightbox(photo.photo_id,photo.relative_path,used?{primary:{label:`Już w Scenie ${used}`,disabled:true}}:{primary:{label:'Dodaj do filmu',run:()=>addPhotoToStoryboard(photo)}})};const label=document.createElement('div');label.textContent=photo.relative_path;item.append(img,label);if(used){const badge=document.createElement('span');badge.className='alt-badge';badge.textContent=`Już w Scenie ${used}`;item.append(badge)}const add=document.createElement('button');add.className='btn secondary';add.textContent='Dodaj to zdjęcie';add.disabled=!!used;add.dataset.conflictDisabled=used?'true':'false';add.title=used?`Zdjęcie jest już w Scenie ${used}`:'';add.onclick=event=>{event.preventDefault();event.stopPropagation();addPhotoToStoryboard(photo)};item.append(add);return item}
$('addPhoto').onclick=async()=>{if(!$('photoPicker').classList.contains('hidden')){$('photoPicker').classList.add('hidden');return}try{const r=await api('/api/project/'+encodeURIComponent(project.project_id)+'/photos',null,'GET');allPhotos=r.photos;$('photoPicker').replaceChildren();$('photoPicker').classList.remove('hidden');r.episodes.forEach(e=>{const h=document.createElement('h3');h.textContent=e.title;$('photoPicker').append(h);const grid=document.createElement('div');grid.className='alt-grid';e.photos.forEach(photo=>grid.append(makePickerCard(photo)));$('photoPicker').append(grid)})}catch(error){humanError(error);toast(`Nie udało się wczytać zdjęć: ${error.message||'błąd serwera'}`)}};
let lightboxPhotoId=null,lightboxPrimaryHandler=null,lightboxSecondaryHandler=null;function configureLightboxAction(id,action,handler){const button=$(id);button.classList.toggle('hidden',!action);button.textContent=action?.label||'';button.disabled=!!action?.disabled;button.onclick=event=>{event.preventDefault();event.stopPropagation();const run=handler;closePhotoLightbox();run?.()}}
function closePhotoLightbox(){$('photoLightbox').classList.add('hidden');lightboxPhotoId=null;lightboxPrimaryHandler=null;lightboxSecondaryHandler=null;configureLightboxAction('lightboxPrimaryAction',null,null);configureLightboxAction('lightboxSecondaryAction',null,null);if(project)syncActions()}
$('closeLightbox').onclick=event=>{event.preventDefault();event.stopPropagation();closePhotoLightbox()};$('photoLightbox').onclick=e=>{if(e.target===$('photoLightbox'))closePhotoLightbox()};async function openLightbox(photoId,label,actions=null){lightboxPhotoId=photoId;lightboxPrimaryHandler=actions?.primary?.run||null;lightboxSecondaryHandler=actions?.secondary?.run||null;$('lightboxTitle').textContent=label?`Podgląd · ${label}`:'Podgląd zdjęcia';$('lightboxImage').src='/api/projects/'+encodeURIComponent(project.project_id)+'/original/'+encodeURIComponent(photoId);configureLightboxAction('lightboxPrimaryAction',actions?.primary,lightboxPrimaryHandler);configureLightboxAction('lightboxSecondaryAction',actions?.secondary,lightboxSecondaryHandler);$('photoLightbox').classList.remove('hidden')};$('openSystemPhoto').onclick=async event=>{event.preventDefault();event.stopPropagation();try{await api('/api/projects/'+encodeURIComponent(project.project_id)+'/open-original',{photo_id:lightboxPhotoId});toast('Otworzono oryginalne zdjęcie w systemowej przeglądarce.')}catch(e){humanError(e)}};
$('backConcepts').onclick=async()=>{previousConceptId=project.storyboard?.concept_id??project.state.selected_concept??selectedConcept;selectedConcept=null;project.state.selected_concept=null;try{await saveState();setStep2Mode('concepts');$('conceptPicker').scrollIntoView({behavior:'smooth',block:'start'})}catch(e){humanError(e)}};$('cancelConceptChange').onclick=async()=>{selectedConcept=previousConceptId??project.storyboard?.concept_id??null;project.state.selected_concept=selectedConcept;try{await saveState();setStep2Mode('editor')}catch(e){humanError(e)}};$('aiFeedback').onclick=()=>$('feedbackBox').classList.toggle('hidden');$('sendFeedback').onclick=()=>{const text=$('feedbackText').value.trim();if(!text)return;startTask('/storyboard',$('sendFeedback'),'Poprawiam scenariusz…',{feedback:text,pace:project.storyboard.pace,concept:project.storyboard.concept_id,ordering_mode:project.storyboard.ordering_mode||$('ordering').value,focus_person:project.storyboard.focus_person||$('focusPerson').value,narrator_mode:$('narratorMode').value,participants:$('creditPeople').value.trim(),min_scenes:Number($('minScenes').value),max_scenes:Number($('maxScenes').value),title:$('storyboardTitle').value.trim(),force:true})};
document.querySelectorAll('[data-profile]').forEach(b=>b.onclick=()=>{selectedProfile=b.dataset.profile;document.querySelectorAll('[data-profile]').forEach(x=>x.classList.toggle('selected',x===b));updateDownloadLink()});$('renderBtn').onclick=async()=>{const saved=await editScene({action:'title',title:$('storyboardTitle').value.trim()});if(saved)startTask('/render',$('renderBtn'),'Przygotowuję render…',{profile:selectedProfile})};$('openVideo').onclick=()=>api('/api/project/'+encodeURIComponent(project.project_id)+'/open-video',{profile:selectedProfile}).catch(humanError);
$('homeBtn').onclick=async()=>{$('landing').append($('newForm'));$('newForm').classList.add('hidden');$('workspace').classList.add('hidden');$('landing').classList.remove('hidden');$('createBtn').classList.remove('hidden');$('saveProjectSettings').classList.add('hidden');$('sourcePath').disabled=false;$('pickSource').disabled=false;project=null;await refreshProjects()};$('settingsBtn').onclick=async()=>{try{const s=await api('/api/settings',null,'GET');$('keyStatus').textContent=s.key.masked?'Klucz ustawiony: '+s.key.masked:'Brak zapisanego klucza';populateModelSelects(s.model,s.vision_model);$('settingsModal').classList.remove('hidden')}catch(e){toast(e.message)}};$('closeSettings').onclick=()=>$('settingsModal').classList.add('hidden');$('clearKey').onclick=async()=>{try{const s=await api('/api/settings',{clear_key:true});$('keyStatus').textContent=s.key.masked?'Klucz ustawiony: '+s.key.masked:'Brak zapisanego klucza';toast('Zapisany klucz usunięty')}catch(e){toast(e.message)}};$('fetchModels').onclick=async()=>{try{const keepMain=$('mainModel').value,keepVision=$('visionModel').value;const r=await api('/api/settings/models',{});$('settingsStatus').textContent='Pobieram listę modeli…';pollJob(r.job_id,j=>{if(j.status==='done'){const options=j.result.models||[];populateModelSelects(keepMain,keepVision,options);$('settingsStatus').textContent=`Znaleziono ${options.length} modeli. Zachowałem dotychczasowe wybory.`}if(j.status==='error'){$('settingsStatus').textContent=j.message;humanError({message:j.message})}})}catch(e){humanError(e)}};$('saveSettings').onclick=async()=>{try{const r=await api('/api/settings',{api_key:$('apiKey').value,model:$('mainModel').value,vision_model:$('visionModel').value});$('apiKey').value='';$('keyStatus').textContent=r.key.masked?'Klucz ustawiony: '+r.key.masked:'Brak zapisanego klucza';$('settingsStatus').textContent='Ustawienia zapisane lokalnie.';toast('Zapisano ustawienia')}catch(e){$('settingsStatus').textContent=e.message}};
$('landing').classList.remove('hidden');refreshProjects().catch(humanError);
</script></body></html>"""


def render_page(token: str) -> bytes:
    return _PAGE.replace("const TOKEN=__TOKEN__;", "const TOKEN=" + json.dumps(token) + ";").encode("utf-8")


MUSIC_VOLUME_LEVELS = (0.2, 0.4, 0.65)


def normalize_music_volume(value: Any) -> float:
    """Map legacy/custom settings to one of the safe, non-silent UI levels."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.4
    if not math.isfinite(number) or number <= 0:
        return 0.4
    return min(MUSIC_VOLUME_LEVELS, key=lambda level: abs(level - number))


def _clean_state(state: dict[str, Any], *, base: dict[str, Any] | None = None) -> dict[str, Any]:
    previous = dict(base or {})
    text_fields = {
        "project_name": 120, "title": 120, "source_dir": 2048, "music_path": 2048, "notes": 4000, "answers": 4000,
        "subtitle": 100, "year": 100, "focus_person": 240,
        "credit_people": 180, "credit_places": 180, "credit_other": 180,
    }
    for key, limit in text_fields.items():
        if key not in state:
            continue
        value = state[key]
        if not isinstance(value, str) or len(value) > limit:
            raise ValueError(f"Nieprawidłowa wartość pola {key}.")
        previous[key] = value.strip() if key != "notes" else value
    if "project_name" not in previous:
        # Compatibility for direct app callers using the pre-project_name shape.
        previous["project_name"] = previous.get("title", "")
    choices = {
        "pace": {"spokojne", "naturalne", "dynamiczne"},
        "ordering_mode": {"auto", "chronological", "thematic", "person"},
        "duration_preset": {"short", "standard", "long", "custom"},
        "transitions": {"classic", "mixed", "dynamic"},
        "motion": {"soft", "standard", "off"},
        "portrait_background": {"blur", "black"},
        "caption_style": {"cinema", "adaptive", "box"},
        "narrator_mode": {"auto", "we", "i", "impersonal"},
    }
    for key, allowed in choices.items():
        if key in state:
            if state[key] not in allowed:
                raise ValueError(f"Nieprawidłowa wartość pola {key}.")
            previous[key] = state[key]
    if "selected_concept" in state:
        value = state["selected_concept"]
        if value is not None and (isinstance(value, bool) or value not in (1, 2, 3)):
            raise ValueError("Wybierz jedną z trzech opowieści.")
        previous["selected_concept"] = value
    if "answers_by_question" in state:
        mapping = state["answers_by_question"]
        if not isinstance(mapping, dict) or len(mapping) > 40:
            raise ValueError("Nieprawidłowa mapa odpowiedzi na pytania.")
        normalized_mapping = {}
        for question, answer in mapping.items():
            if not isinstance(question, str) or not isinstance(answer, str) or len(question) > 500 or len(answer) > 400:
                raise ValueError("Nieprawidłowa mapa odpowiedzi na pytania.")
            key = " ".join(question.split()).casefold()
            value = answer.strip()
            if key and value:
                normalized_mapping[key] = value
        if sum(len(key) + len(value) for key, value in normalized_mapping.items()) > 16000:
            raise ValueError("Mapa odpowiedzi na pytania jest za długa.")
        previous["answers_by_question"] = normalized_mapping
    for key in ("include_credits",):
        if key in state:
            if not isinstance(state[key], bool):
                raise ValueError(f"Pole {key} musi być włączone albo wyłączone.")
            previous[key] = state[key]
    for key in ("min_scenes", "max_scenes"):
        if key in state:
            value = state[key]
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 65:
                raise ValueError("Liczba scen musi mieścić się w zakresie 1–65.")
            previous[key] = value
    if "music_volume" in state:
        value = state["music_volume"]
        if value in (None, ""):
            volume = 0.4
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)) or float(value) > 1:
            raise ValueError("Głośność muzyki musi być liczbą z zakresu 0–1.")
        else:
            volume = normalize_music_volume(value)
        previous["music_volume"] = volume
    else:
        previous["music_volume"] = normalize_music_volume(previous.get("music_volume", 0.4))
    if previous.get("min_scenes", 1) > previous.get("max_scenes", 65):
        raise ValueError("Minimalna liczba scen nie może przekraczać maksymalnej.")
    previous.setdefault("pace", "naturalne")
    previous.setdefault("ordering_mode", "auto")
    previous.setdefault("duration_preset", "standard")
    previous.setdefault("min_scenes", 25)
    previous.setdefault("max_scenes", 35)
    previous.setdefault("include_credits", True)
    previous.setdefault("transitions", "mixed")
    previous.setdefault("motion", "standard")
    previous.setdefault("portrait_background", "blur")
    previous.setdefault("caption_style", "cinema")
    previous.setdefault("narrator_mode", "auto")
    return previous


class ProjectBusyError(RuntimeError):
    """Raised when a project is being modified by a background job."""


class CreatorApp:
    def __init__(self, repo_root: str | os.PathLike[str] | None = None):
        self.repo_root = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
        self.data_root = self.repo_root / "data"
        if self.data_root.is_symlink():
            raise ValueError("Katalog danych nie może być linkiem symbolicznym.")
        self.project_root = self.data_root / "story_projects"
        if self.project_root.is_symlink():
            raise ValueError("Katalog projektów nie może być linkiem symbolicznym.")
        self.project_root.mkdir(parents=True, exist_ok=True)
        if self.project_root.resolve(strict=True).parent != self.data_root.resolve(strict=True):
            raise ValueError("Katalog projektów musi znajdować się bezpośrednio w lokalnym katalogu data.")
        self.config_path = self.repo_root / "config.yaml"
        self.secret_path = self.repo_root / "data" / "creator_secrets.json"
        self.jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = threading.RLock()
        self.active_project_jobs: dict[str, str] = {}
        self.project_mutation_locks: dict[str, threading.RLock] = {}
        self.last_rendered_outputs: dict[str, str] = {}

    def _project_lock(self, project_id: str) -> threading.RLock:
        with self._jobs_lock:
            return self.project_mutation_locks.setdefault(project_id, threading.RLock())

    def _assert_project_idle(self, project_id: str) -> None:
        with self._jobs_lock:
            if project_id in self.active_project_jobs:
                raise ProjectBusyError("Trwa generowanie filmu — edycja będzie dostępna po zakończeniu.")

    def _project_output(self, project_id: str, preferred_profile: str | None = None) -> str | None:
        folder = self._project_dir(project_id)
        last = self.last_rendered_outputs.get(project_id)
        if not last:
            marker = folder / ".creator_last_output"
            if marker.is_file() and not marker.is_symlink():
                try:
                    last = marker.read_text(encoding="utf-8").strip()
                except (OSError, UnicodeError):
                    last = None
        candidates = [last, f"output_{preferred_profile}.mp4" if isinstance(preferred_profile, str) and preferred_profile in {"draft", "final"} else None,
                      "output_final.mp4", "output_draft.mp4"]
        for filename in candidates:
            if filename and Path(filename).name == filename and filename.casefold().endswith(".mp4"):
                path = folder / filename
                if path.is_file() and not path.is_symlink():
                    return filename
        return None

    def _project_dir(self, project_id: str, *, require: bool = True) -> Path:
        slug = safe_project_id(project_id)
        candidate = self.project_root / slug
        if candidate.is_symlink():
            raise ValueError("Nie można otworzyć projektu będącego linkiem symbolicznym.")
        resolved = candidate.resolve(strict=require)
        root = self.project_root.resolve(strict=True)
        if resolved.parent != root or not resolved.is_dir():
            raise ValueError("Nieprawidłowy katalog projektu.")
        return resolved

    @staticmethod
    def _read_json(path: Path, description: str) -> dict[str, Any]:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Nie znaleziono {description}.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Nieprawidłowy plik {description}.")
        return data

    def _state(self, folder: Path) -> dict[str, Any]:
        path = folder / "creator_state.json"
        if not path.is_file() or path.is_symlink():
            return _clean_state({})
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("schema_version") == CREATOR_STATE_SCHEMA and isinstance(data.get("state"), dict):
                raw_state = dict(data["state"])
                if "project_name" not in raw_state:
                    # Old creators used `title` for the project name and
                    # `subtitle` for the intro title. Move those values once.
                    raw_state["project_name"] = raw_state.get("title", "")
                    raw_state["title"] = raw_state.get("subtitle", "")
                    raw_state["subtitle"] = ""
                return _clean_state(raw_state)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            pass
        return _clean_state({})

    def _save_state(self, folder: Path, changes: dict[str, Any]) -> dict[str, Any]:
        state = _clean_state(changes, base=self._state(folder))
        _atomic_write_json(folder / "creator_state.json", {"schema_version": CREATOR_STATE_SCHEMA, "state": state})
        notes = state.get("notes", "")
        (folder / "user_notes.txt").write_text(notes, encoding="utf-8", newline="\n")
        self._write_project_render_files(folder, state)
        return state

    @staticmethod
    def _write_text_atomic(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
                handle.write(text)
            os.replace(temp_name, path)
        finally:
            try:
                os.unlink(temp_name)
            except OSError:
                pass

    def _write_project_render_files(self, folder: Path, state: dict[str, Any]) -> None:
        try:
            import yaml
            dumper: Callable[[Any], str] = lambda value: yaml.safe_dump(value, allow_unicode=True, sort_keys=False)
        except ImportError:
            dumper = lambda value: json.dumps(value, ensure_ascii=False, indent=2)
        if state.get("include_credits", True):
            sections = []
            for heading, line in (
                ("Kto był", state.get("credit_people", "")),
                ("Miejsca / wyprawa", state.get("credit_places", "")),
                ("Muzyka / inne", state.get("credit_other", "")),
            ):
                if line:
                    sections.append({"heading": heading, "lines": [line]})
            credits = {"subtitle": state.get("subtitle") or None, "year": state.get("year") or None, "sections": sections}
            self._write_text_atomic(folder / "credits.yaml", dumper(credits))
        transitions = {
            "classic": ["fade"],
            "mixed": ["fade", "smoothleft", "fade", "smoothright"],
            "dynamic": ["fade", "wipeleft", "fade", "zoomin"],
        }[state.get("transitions", "mixed")]
        motion = state.get("motion", "standard")
        render_values = {
            "include_credits": bool(state.get("include_credits", True)),
            "portrait_background": state.get("portrait_background", "blur"),
            "caption_style": state.get("caption_style", "cinema"),
            "subtitle": state.get("subtitle") or "",
            "year": state.get("year") or "",
            "transitions": transitions,
            "ken_burns_zoom": {"soft": 0.1, "standard": 0.18, "off": 0.0}[motion],
            "ken_burns_pan": {"soft": 0.5, "standard": 0.72, "off": 0.0}[motion],
            "music_volume": normalize_music_volume(state.get("music_volume", 0.4)),
        }
        self._write_text_atomic(folder / "creator_render_config.yaml", dumper({"render": render_values}))

    def _manifest(self, folder: Path) -> dict[str, Any]:
        doc = self._read_json(folder / "manifest.json", "manifestu projektu")
        if not isinstance(doc.get("photos"), list):
            raise ValueError("Manifest nie zawiera listy zdjęć.")
        return doc

    def _stage(self, folder: Path, manifest: dict[str, Any]) -> str:
        if any(folder.glob("output_*.mp4")):
            return "film"
        storyboard = folder / "storyboard.json"
        if storyboard.is_file():
            return "storyboard"
        if (folder / "story_concepts.json").is_file():
            return "concepts"
        notes_path = folder / "vision_notes.json"
        if notes_path.is_file():
            try:
                notes = self._read_json(notes_path, "opisów zdjęć").get("photos", [])
                moments = self._read_json(folder / "moments.json", "epizodów")
                selected = moments.get("vision_photo_ids") or [p["photo_id"] for p in manifest["photos"]]
                if len(notes) >= len(selected):
                    return "described"
            except (OSError, ValueError):
                pass
        return "scanned"

    def _summary(self, project_id: str, folder: Path) -> dict[str, Any]:
        manifest = self._manifest(folder)
        photos = manifest["photos"]
        moments = self._read_json(folder / "moments.json", "epizodów") if (folder / "moments.json").is_file() else {"episodes": []}
        state = self._state(folder)
        stage = self._stage(folder, manifest)
        selected = moments.get("vision_photo_ids") or []
        selected_ids = [photo_id for photo_id in selected if isinstance(photo_id, str)] if isinstance(selected, list) else []
        selected_count = len(selected_ids) if selected_ids else min(len(photos), 150)
        vision_completed = 0
        notes_path = folder / "vision_notes.json"
        if notes_path.is_file() and not notes_path.is_symlink():
            try:
                notes_doc = self._read_json(notes_path, "opisów zdjęć")
                noted_ids = {item.get("photo_id") for item in notes_doc.get("photos", []) if isinstance(item, dict)}
                vision_completed = len(noted_ids.intersection(selected_ids)) if selected_ids else min(len(noted_ids), selected_count)
            except (OSError, ValueError, json.JSONDecodeError):
                vision_completed = 0
        cover_id = next((p.get("photo_id") for p in photos if p.get("photo_id")), None)
        storyboard = None
        concepts = None
        if (folder / "storyboard.json").is_file():
            try:
                storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
            except ValueError:
                storyboard = None
        if (folder / "story_concepts.json").is_file():
            try:
                concepts = self._read_json(folder / "story_concepts.json", "pomysłów na opowieść")
            except ValueError:
                concepts = None
        return {
            "project_id": project_id,
            "title": state.get("project_name") or project_id,
            "photo_count": len(photos),
            "episode_count": len(moments.get("episodes", [])),
            "selected_count": selected_count,
            "vision_completed_count": vision_completed,
            "vision_pending_count": max(0, selected_count - vision_completed),
            "stage": stage,
            "busy": project_id in self.active_project_jobs,
            "last_rendered_output": self._project_output(project_id),
            "state": state,
            "storyboard": storyboard,
            "concepts": concepts,
            "cover_url": f"/api/projects/{project_id}/preview/{cover_id}" if cover_id else None,
        }

    def list_projects(self) -> list[dict[str, Any]]:
        result = []
        if not self.project_root.exists():
            return []
        for folder in self.project_root.iterdir():
            if folder.is_symlink() or not folder.is_dir():
                continue
            try:
                slug = safe_project_id(folder.name)
                summary = self._summary(slug, folder.resolve(strict=True))
                summary.pop("state", None)
                summary.pop("storyboard", None)
                summary.pop("concepts", None)
                result.append(summary)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
        return sorted(result, key=lambda item: (self._project_dir(item["project_id"]).stat().st_mtime_ns, item["project_id"]), reverse=True)

    def project(self, project_id: str) -> dict[str, Any]:
        folder = self._project_dir(project_id)
        return self._summary(project_id, folder)

    def save_project_state(self, project_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        with self._project_lock(project_id):
            self._assert_project_idle(project_id)
            folder = self._project_dir(project_id)
            previous_title = self._state(folder).get("title")
            state = self._save_state(folder, changes)
            if "title" in changes and state.get("title") != previous_title and (folder / "storyboard.json").is_file():
                storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
                storyboard["title"] = state.get("title") or storyboard.get("title") or project_id
                self.save_storyboard(project_id, storyboard)
            return state

    def _project_photos(self, project_id: str) -> tuple[Path, dict[str, Any], dict[str, Any]]:
        folder = self._project_dir(project_id)
        manifest = self._manifest(folder)
        moments = self._read_json(folder / "moments.json", "epizodów") if (folder / "moments.json").is_file() else {"episodes": []}
        return folder, manifest, moments

    def storyboard_preview(self, project_id: str) -> str:
        folder = self._project_dir(project_id)
        path = folder / "storyboard_preview.html"
        if path.is_symlink() or not path.is_file() or path.resolve(strict=True).parent != folder:
            raise ValueError("Nie ma jeszcze podglądu scenariusza.")
        return path.read_text(encoding="utf-8")

    @staticmethod
    def _is_within_path(path: Path, root: Path) -> bool:
        """Compare resolved filesystem paths portably (including Windows case/separators)."""
        path_text = os.path.normcase(os.path.abspath(os.fspath(path)))
        root_text = os.path.normcase(os.path.abspath(os.fspath(root)))
        try:
            return os.path.commonpath((path_text, root_text)) == root_text
        except (OSError, ValueError):
            return False

    def thumbnail(self, project_id: str, photo_id: str) -> bytes:
        if not PHOTO_ID_RE.fullmatch(photo_id):
            raise ValueError("Nieprawidłowy identyfikator zdjęcia.")
        folder, manifest, _moments = self._project_photos(project_id)
        photo = next((photo for photo in manifest["photos"] if photo.get("photo_id") == photo_id), None)
        stored_preview = str(photo.get("preview_path", "")).replace("\\", "/") if photo else ""
        expected_preview = f"previews/{photo_id}.jpg"
        if photo is None or stored_preview != expected_preview:
            raise ValueError("Nie znaleziono miniatury.")

        # Build from the validated POSIX-relative manifest path, while accepting
        # legacy Windows separators. Never let manifest text escape this project.
        preview_root = folder / "previews"
        path = folder.joinpath(*Path(expected_preview).parts)
        if preview_root.is_symlink() or path.is_symlink() or not path.is_file():
            raise ValueError("Nie znaleziono miniatury.")
        resolved_root = preview_root.resolve(strict=True)
        resolved_path = path.resolve(strict=True)
        if not self._is_within_path(resolved_path, resolved_root):
            raise ValueError("Nie znaleziono miniatury.")
        return resolved_path.read_bytes()

    def original_photo_path(self, project_id: str, photo_id: str) -> Path:
        if not isinstance(photo_id, str) or not PHOTO_ID_RE.fullmatch(photo_id):
            raise ValueError("Nieprawidłowy identyfikator zdjęcia.")
        folder, manifest, _moments = self._project_photos(project_id)
        photo = next((item for item in manifest["photos"] if item.get("photo_id") == photo_id), None)
        if not photo or not isinstance(photo.get("relative_path"), str):
            raise ValueError("Nie znaleziono oryginalnego zdjęcia.")
        source_value = manifest.get("source_root")
        if not isinstance(source_value, str) or not source_value:
            raise ValueError("Nie znaleziono folderu oryginalnych zdjęć.")
        source_root = Path(source_value).resolve(strict=True)
        relative = PurePosixPath(photo["relative_path"].replace("\\", "/"))
        if relative.is_absolute() or PureWindowsPath(photo["relative_path"]).is_absolute() or PureWindowsPath(photo["relative_path"]).drive or any(part in {"", ".", ".."} for part in relative.parts):
            raise ValueError("Nieprawidłowa ścieżka oryginalnego zdjęcia.")
        target = source_root.joinpath(*relative.parts)
        if target.is_symlink() or not target.is_file():
            raise ValueError("Nie znaleziono oryginalnego zdjęcia.")
        resolved = target.resolve(strict=True)
        if not self._is_within_path(resolved, source_root):
            raise ValueError("Nieprawidłowa ścieżka oryginalnego zdjęcia.")
        return resolved

    def open_original_photo(self, project_id: str, photo_id: str) -> None:
        target = self.original_photo_path(project_id, photo_id)
        if sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def alternatives(self, project_id: str, photo_id: str, query: str | None = None) -> dict[str, list[dict[str, Any]]]:
        """Return burst alternatives and locally ranked semantic matches or query results."""
        if query is not None and (not isinstance(query, str) or len(query) > 200):
            raise ValueError("Hasło wyszukiwania może mieć maksymalnie 200 znaków.")
        query = query.strip() if isinstance(query, str) else ""
        if not isinstance(photo_id, str) or not PHOTO_ID_RE.fullmatch(photo_id):
            raise ValueError("Nieprawidłowy identyfikator zdjęcia.")
        folder, manifest, moments = self._project_photos(project_id)
        by_id = {photo["photo_id"]: photo for photo in manifest["photos"]}
        if photo_id not in by_id:
            raise ValueError("Nie znaleziono zdjęcia.")

        same_ids: list[str] = []
        for episode in moments.get("episodes", []):
            if not isinstance(episode, dict):
                continue
            alternatives = episode.get("alternatives", {}).get(photo_id)
            if alternatives is None:
                for burst in episode.get("bursts", []):
                    if isinstance(burst, dict) and photo_id in burst.get("photo_ids", []):
                        alternatives = [pid for pid in burst.get("photo_ids", []) if pid != photo_id]
                        break
            if alternatives is None and photo_id in episode.get("photo_ids", []):
                alternatives = [pid for pid in episode["photo_ids"] if pid != photo_id]
            if isinstance(alternatives, list):
                same_ids = list(dict.fromkeys(pid for pid in alternatives if pid in by_id and pid != photo_id))
                break

        notes_by_id: dict[str, str] = {}
        notes_path = folder / "vision_notes.json"
        if notes_path.is_file() and not notes_path.is_symlink():
            try:
                document = json.loads(notes_path.read_text(encoding="utf-8"))
                items = document.get("photos", []) if isinstance(document, dict) else []
                if isinstance(items, list):
                    for item in items:
                        if not isinstance(item, dict):
                            continue
                        note_id, note = item.get("photo_id"), item.get("vision_notes")
                        if note_id in by_id and isinstance(note, str) and note.strip():
                            notes_by_id[note_id] = note[:600]
            except (OSError, UnicodeError, json.JSONDecodeError):
                notes_by_id = {}

        explicit_notes = dict(notes_by_id)
        # Vision analyzes one representative per burst. Let its description
        # provide local matching context for unselected photos in that burst.
        for episode in moments.get("episodes", []):
            if not isinstance(episode, dict):
                continue
            for burst in episode.get("bursts", []):
                if not isinstance(burst, dict):
                    continue
                burst_ids = [pid for pid in burst.get("photo_ids", []) if pid in by_id]
                representative_note = next((notes_by_id[pid] for pid in burst_ids if pid in notes_by_id), "")
                if representative_note:
                    for pid in burst_ids:
                        notes_by_id.setdefault(pid, representative_note)

        def image_features(text: str) -> tuple[set[str], set[str], bool, bool]:
            ascii_text = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode("ascii")
            tokens = set(re.findall(r"[a-z0-9]{3,}", ascii_text))
            motif_tokens = {token for token in tokens if any(
                token.startswith(alias) or (len(token) >= 4 and alias.startswith(token))
                for aliases in _MOTIF_ALIASES.values() for alias in aliases
            )}
            motifs = {motif for motif, aliases in _MOTIF_ALIASES.items() if any(
                token.startswith(alias) or (len(token) >= 4 and alias.startswith(token))
                for token in tokens for alias in aliases
            )}
            words = tokens - _POLISH_STOP_WORDS - _MOTIF_WORDS - motif_tokens
            has_people = bool(tokens & _PEOPLE_WORDS) or any(
                token.startswith(prefix) for token in tokens for prefix in _PEOPLE_PREFIXES
            )
            inside_car = bool(tokens & _CAR_INTERIOR_WORDS) or any(
                token.startswith(prefix) for token in tokens for prefix in _CAR_INTERIOR_PREFIXES
            )
            return words, motifs, has_people, inside_car

        base_words, base_motifs, base_has_people, base_inside_car = image_features(notes_by_id.get(photo_id, ""))
        source_features = base_words | base_motifs
        blocked = set(same_ids) | {photo_id}
        burst_for_photo: dict[str, str] = {}
        for episode_index, episode in enumerate(moments.get("episodes", [])):
            if not isinstance(episode, dict):
                continue
            moment_key = str(episode.get("moment_id") or f"moment-{episode_index}")
            for burst_index, burst in enumerate(episode.get("bursts", [])):
                if not isinstance(burst, dict):
                    continue
                burst_key = f"{moment_key}:{burst.get('burst_id') or burst_index}"
                for pid in burst.get("photo_ids", []):
                    if pid in by_id:
                        burst_for_photo.setdefault(pid, burst_key)

        if query:
            suffixes = ("ami", "ach", "owie", "ymi", "ych", "emu", "ego", "iej", "iem", "ów", "om", "em", "ie", "ym", "y", "a", "e", "u", "ą", "ę")

            def root_matches(left: str, right: str) -> bool:
                return left == right or (min(len(left), len(right)) >= 3 and (left.startswith(right) or right.startswith(left)))

            def query_terms(text: str) -> list[str]:
                normalized = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode("ascii")
                result = []
                for token in re.findall(r"[a-z0-9]{2,}", normalized):
                    if token in _POLISH_STOP_WORDS:
                        continue
                    stem = token
                    for suffix in suffixes:
                        if len(stem) - len(suffix) >= 3 and stem.endswith(suffix):
                            stem = stem[:-len(suffix)]
                            break
                    if stem and stem not in result:
                        result.append(stem)
                return result[:12]

            requested_terms = query_terms(query)
            if requested_terms:
                motif_stems = {
                    motif: {query_terms(alias)[0] for alias in aliases if query_terms(alias)}
                    for motif, aliases in _MOTIF_ALIASES.items()
                }
                query_motifs = {
                    term: {motif for motif, stems in motif_stems.items() if any(root_matches(term, stem) for stem in stems)}
                    for term in requested_terms
                }
                query_results: dict[str, tuple[float, str]] = {}
                for candidate_id, photo in by_id.items():
                    if candidate_id in blocked:
                        continue
                    tags = photo.get("folder_tags", [])
                    if not isinstance(tags, list):
                        tags = []
                    searchable = " ".join([
                        explicit_notes.get(candidate_id, ""),
                        str(photo.get("relative_path") or ""),
                        " ".join(tag for tag in tags if isinstance(tag, str)),
                    ])
                    candidate_terms = set(query_terms(searchable))
                    candidate_motifs = {
                        motif for motif, stems in motif_stems.items()
                        if any(root_matches(candidate, stem) for candidate in candidate_terms for stem in stems)
                    }
                    score = 0.0
                    for term in requested_terms:
                        if any(root_matches(term, candidate) for candidate in candidate_terms):
                            score += 2.0
                        elif query_motifs.get(term, set()) & candidate_motifs:
                            score += 1.0
                    if score < len(requested_terms):
                        continue
                    if candidate_id in explicit_notes:
                        score += 0.25
                    burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
                    previous = query_results.get(burst_key)
                    if previous is None or score > previous[0] or (score == previous[0] and candidate_id < previous[1]):
                        query_results[burst_key] = (score, candidate_id)
                query_cards = []
                for score, candidate_id in sorted(query_results.values(), key=lambda pair: (-pair[0], pair[1]))[:12]:
                    card = self._photo_card(project_id, by_id[candidate_id])
                    card["similarity"] = round(min(1.0, score / (2 * len(requested_terms) + 0.25)), 3)
                    query_cards.append(card)
                return {
                    "same_moment": [self._photo_card(project_id, by_id[pid]) for pid in same_ids],
                    "similar": query_cards,
                }

        # Similar matches must have an actual Vision description. Inherited
        # burst context helps score an unselected base photo, but must not turn
        # every unlabelled frame in another burst into a duplicate suggestion.
        scored_by_burst: dict[str, tuple[float, str]] = {}
        strong_motifs = {"sea", "beach", "cliff", "camel", "cattle", "trees", "coffee_terrace", "vehicle", "fog", "cave", "gate"}
        if source_features:
            for candidate_id, note in notes_by_id.items():
                if candidate_id in blocked or candidate_id not in explicit_notes:
                    continue
                candidate_words, candidate_motifs, candidate_has_people, candidate_inside_car = image_features(note)
                if not base_has_people and not base_inside_car and (candidate_has_people or candidate_inside_car):
                    continue
                if base_inside_car and not candidate_inside_car:
                    continue
                shared_motifs = base_motifs & candidate_motifs
                shared_words = base_words & candidate_words
                matched_features = len(shared_motifs) + len(shared_words)
                if matched_features < 2 and not (shared_motifs & strong_motifs):
                    continue
                candidate_features = candidate_words | candidate_motifs
                score = (2.0 * len(shared_motifs) + len(shared_words)) / math.sqrt(len(source_features) * len(candidate_features))
                burst_key = burst_for_photo.get(candidate_id, f"single:{candidate_id}")
                previous = scored_by_burst.get(burst_key)
                if previous is None or score > previous[0] or (score == previous[0] and candidate_id < previous[1]):
                    scored_by_burst[burst_key] = (score, candidate_id)

        scored = sorted(((score, candidate_id) for score, candidate_id in scored_by_burst.values()), key=lambda pair: (-pair[0], pair[1]))
        similar = []
        for score, candidate_id in scored[:12]:
            card = self._photo_card(project_id, by_id[candidate_id])
            card["similarity"] = round(score, 3)
            similar.append(card)
        return {
            "same_moment": [self._photo_card(project_id, by_id[pid]) for pid in same_ids],
            "similar": similar,
        }

    def _photo_card(self, project_id: str, photo: dict[str, Any]) -> dict[str, Any]:
        return {"photo_id": photo["photo_id"], "relative_path": photo.get("relative_path", ""), "taken_at": photo.get("taken_at"), "thumb_url": f"/api/projects/{project_id}/preview/{photo['photo_id']}"}

    def photo_groups(self, project_id: str) -> dict[str, Any]:
        _folder, manifest, moments = self._project_photos(project_id)
        by_id = {photo["photo_id"]: photo for photo in manifest["photos"]}
        episodes = []
        assigned = set()
        for index, episode in enumerate(moments.get("episodes", []), start=1):
            if not isinstance(episode, dict):
                continue
            ids = episode.get("photo_ids", [])
            assigned.update(ids)
            episodes.append({"title": f"Chwila {index} · {episode.get('taken_at_start') or 'bez daty'}", "photos": [self._photo_card(project_id, by_id[pid]) for pid in ids if pid in by_id]})
        leftovers = [photo for photo in manifest["photos"] if photo.get("photo_id") not in assigned]
        if leftovers:
            episodes.append({"title": "Pozostałe zdjęcia", "photos": [self._photo_card(project_id, photo) for photo in leftovers]})
        return {"photos": [self._photo_card(project_id, photo) for photo in manifest["photos"]], "episodes": episodes}

    def save_storyboard(self, project_id: str, storyboard: dict[str, Any]) -> dict[str, Any]:
        folder, manifest, _moments = self._project_photos(project_id)
        photos = manifest["photos"]
        by_id = {photo["photo_id"]: photo for photo in photos}
        scenes = storyboard.get("scenes")
        if not isinstance(scenes, list) or not 1 <= len(scenes) <= 65:
            raise ValueError("Scenariusz musi zawierać od 1 do 65 scen.")
        seen = set()
        cleaned = []
        for index, scene in enumerate(scenes, start=1):
            if not isinstance(scene, dict) or scene.get("photo_id") not in by_id or scene["photo_id"] in seen:
                raise ValueError("Każda scena musi wskazywać inne zdjęcie z tego projektu.")
            photo_id = scene["photo_id"]
            seen.add(photo_id)
            caption = scene.get("caption", "")
            duration = scene.get("duration_s", 5.0)
            if not isinstance(caption, str) or len(caption) > 600:
                raise ValueError("Podpis musi mieć maksymalnie 600 znaków.")
            if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not 2 <= float(duration) <= 12:
                raise ValueError("Czas zdjęcia musi mieścić się w zakresie 2–12 sekund.")
            cleaned.append({"scene_order": index, "photo_id": photo_id, "caption": caption.strip(), "duration_s": float(duration), "uncertain": bool(scene.get("uncertain", False)), "facts_used": scene.get("facts_used", []) if isinstance(scene.get("facts_used", []), list) else []})
        saved_state = self._state(folder)
        title = storyboard.get("title") or saved_state.get("title") or saved_state.get("project_name") or project_id
        if not isinstance(title, str) or len(title) > 140:
            raise ValueError("Tytuł scenariusza jest nieprawidłowy.")
        old = None
        try:
            old = self._read_json(folder / "storyboard.json", "scenariusza")
        except ValueError:
            pass
        result = {"schema_version": "storyboard-v1", "title": title.strip(), "scenes": cleaned}
        for key in ("pace", "concept_id", "concept_title", "ordering_mode", "focus_person", "narrator_mode", "narrator_voice", "participants"):
            if key in storyboard:
                result[key] = storyboard[key]
            elif isinstance(old, dict) and key in old:
                result[key] = old[key]
        _atomic_write_json(folder / "storyboard.json", result)
        from .ai.pipeline import _write_storyboard_preview
        _write_storyboard_preview(folder, result, photos)
        return result

    def edit_scene(self, project_id: str, operation: dict[str, Any]) -> dict[str, Any]:
        with self._project_lock(project_id):
            self._assert_project_idle(project_id)
            return self._edit_scene_unlocked(project_id, operation)

    def _edit_scene_unlocked(self, project_id: str, operation: dict[str, Any]) -> dict[str, Any]:
        folder = self._project_dir(project_id)
        storyboard = self._read_json(folder / "storyboard.json", "scenariusza")
        scenes = storyboard.get("scenes")
        if not isinstance(scenes, list):
            raise ValueError("Nie znaleziono scenariusza do edycji.")
        action = operation.get("action")
        index = operation.get("index")
        if action == "title":
            title = operation.get("title")
            if not isinstance(title, str) or not title.strip() or len(title) > 140:
                raise ValueError("Tytuł filmu musi mieć od 1 do 140 znaków.")
            storyboard["title"] = title.strip()
        elif action == "add":
            photo_id = operation.get("photo_id")
            position = max(0, min(len(scenes), int(index) + 1 if isinstance(index, int) else len(scenes)))
            scenes.insert(position, {"photo_id": photo_id, "caption": operation.get("caption", ""), "duration_s": 4.0, "facts_used": [], "uncertain": False})
        else:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(scenes):
                raise ValueError("Nieprawidłowa scena.")
            if action == "delete":
                scenes.pop(index)
            elif action in {"move-up", "move-down"}:
                target = index + (-1 if action == "move-up" else 1)
                if 0 <= target < len(scenes):
                    scenes[index], scenes[target] = scenes[target], scenes[index]
            elif action == "replace":
                scenes[index]["photo_id"] = operation.get("photo_id")
            elif action == "update":
                if "caption" in operation:
                    scenes[index]["caption"] = operation["caption"]
                if "duration_s" in operation:
                    scenes[index]["duration_s"] = operation["duration_s"]
            else:
                raise ValueError("Nieznana zmiana sceny.")
        saved = self.save_storyboard(project_id, {**storyboard, "scenes": scenes})
        return {"storyboard": saved, "total_duration_s": sum(scene["duration_s"] for scene in saved["scenes"])}

    def _mask_key(self) -> dict[str, Any]:
        try:
            key = load_api_key()
        except Exception:
            return {"set": False, "masked": None}
        return {"set": True, "masked": "••••" + key[-4:]}

    def settings(self) -> dict[str, Any]:
        raw: dict[str, Any] = {}
        if self.config_path.is_file() and not self.config_path.is_symlink():
            try:
                import yaml
                loaded = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    raw = loaded
            except Exception:
                raw = {}
        model = raw.get("model", "")
        vision_model = raw.get("vision_model", "") or ""
        return {
            "key": self._mask_key(),
            "model": normalize_model_name(model) if isinstance(model, str) else "",
            "vision_model": normalize_model_name(vision_model) if isinstance(vision_model, str) else "",
        }

    def save_settings(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.save_settings_impl(payload)

    def save_settings_impl(self, payload: dict[str, Any]) -> dict[str, Any]:
        if payload.get("clear_key") is True:
            if self.secret_path.exists() and not self.secret_path.is_symlink():
                self.secret_path.unlink()
        api_key = payload.get("api_key", "")
        if api_key:
            if not isinstance(api_key, str) or len(api_key.strip()) < 12 or len(api_key) > 500:
                raise ValueError("Klucz API ma nieprawidłowy format.")
            self.secret_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_json(self.secret_path, {"GEMINI_API_KEY": api_key.strip()})
            try:
                self.secret_path.chmod(0o600)
            except OSError:
                pass
        model = payload.get("model", "")
        vision_model = payload.get("vision_model", "")
        for label, value in (("model", model), ("vision_model", vision_model)):
            if not isinstance(value, str) or len(value) > 180:
                raise ValueError(f"Nieprawidłowa nazwa {label}.")
        model = normalize_model_name(model)
        vision_model = normalize_model_name(vision_model)
        if model:
            import yaml
            raw = {}
            if self.config_path.is_file() and not self.config_path.is_symlink():
                try:
                    prior = yaml.safe_load(self.config_path.read_text(encoding="utf-8"))
                    if isinstance(prior, dict):
                        raw = prior
                except Exception:
                    raw = {}
            raw["model"] = model.strip()
            raw["vision_model"] = vision_model.strip()
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            text = yaml.safe_dump(raw, allow_unicode=True, sort_keys=False)
            self._write_text_atomic(self.config_path, text)
        return self.settings()

    def _friendly_error(self, error: Exception) -> str:
        message = str(error)[:1200]
        folded = message.casefold()
        if "storyboard.json" in folded and "już istnieje" in folded:
            return "Scenariusz jest już zapisany. Potwierdź zastąpienie go nowym scenariuszem w Kreatorze."
        if "503" in folded or "service unavailable" in folded:
            return "Gemini jest chwilowo niedostępny (503). Zapisane opisy są bezpieczne — możesz wznowić analizę bez powtarzania ukończonych zdjęć."
        if "429" in folded or "resource_exhausted" in folded:
            if any(term in folded for term in ("per minute", "rpm", "requests per minute")):
                return "Gemini chwilowo ograniczył liczbę zapytań na minutę. Odczekaj chwilę i spróbuj ponownie; w Ustawieniach możesz wybrać inny model."
            if any(term in folded for term in ("per day", "daily", "per_day")):
                return "Wykorzystano dzienny limit Gemini dla tego modelu. Spróbuj jutro albo wybierz model z dostępnym limitem w Ustawieniach."
            return "Gemini zgłosił limit zapytań (429) — może chodzić o limit na minutę albo na dzień. Odczekaj lub otwórz Ustawienia i wybierz inny model."
        if "brak klucza gemini" in folded or "gemini_api_key" in folded:
            return "Aby użyć funkcji AI, zapisz klucz Gemini w Ustawieniach. Klucz pozostaje tylko na tym komputerze."
        if "config.yaml" in folded or "prawidłową nazwę modelu" in folded or "nie znaleziono config" in folded:
            return "Wybierz model Gemini w Ustawieniach Kreatora, a potem spróbuj ponownie."
        if "ffmpeg" in folded or "ffprobe" in folded:
            return "Do zapisania filmu MP4 brakuje składnika renderującego. Sprawdź sekcję instalacji Kreatora w README."
        # Never echo credentials even if a third-party error includes request details.
        candidates = [os.environ.get("GEMINI_API_KEY", "")]
        try:
            from dotenv import dotenv_values
            candidates.append(dotenv_values(self.repo_root / ".env").get("GEMINI_API_KEY", ""))
        except (ImportError, OSError, UnicodeError):
            pass
        try:
            secret = json.loads(self.secret_path.read_text(encoding="utf-8"))
            if isinstance(secret, dict):
                candidates.append(secret.get("GEMINI_API_KEY", ""))
        except (OSError, UnicodeError, json.JSONDecodeError):
            pass
        for credential in candidates:
            if isinstance(credential, str) and credential:
                message = message.replace(credential, "[ukryty klucz]")
        return message

    def _start_job(self, label: str, action: Callable[[Callable[[int, int, str], None]], Any], *, project_id: str | None = None) -> str:
        job_id = secrets.token_urlsafe(15)
        project_lock = self._project_lock(project_id) if project_id else None
        if project_lock:
            project_lock.acquire()
        try:
            with self._jobs_lock:
                if project_id and project_id in self.active_project_jobs:
                    raise ProjectBusyError("Trwa generowanie filmu — edycja będzie dostępna po zakończeniu.")
                self.jobs[job_id] = {"job_id": job_id, "label": label, "status": "queued", "progress": 0, "message": "W kolejce…", "result": None, "created": time.time()}
                if project_id:
                    self.active_project_jobs[project_id] = job_id
        finally:
            if project_lock:
                project_lock.release()

        def set_phase(phase: str) -> None:
            with self._jobs_lock:
                self.jobs[job_id]["phase"] = phase

        def update(done: int, total: int, message: str) -> None:
            with self._jobs_lock:
                job = self.jobs[job_id]
                job["progress"] = max(0, min(100, int(done * 100 / total))) if total else 0
                job["message"] = str(message)[:500]
                job["completed"] = max(0, int(done))
                job["total"] = max(0, int(total))

        update.set_phase = set_phase  # type: ignore[attr-defined]

        def worker() -> None:
            with self._jobs_lock:
                self.jobs[job_id]["status"] = "running"
                self.jobs[job_id]["message"] = label
            try:
                result = action(update)
            except Exception as exc:
                safe_error = self._friendly_error(exc)
                with self._jobs_lock:
                    job = self.jobs[job_id]
                    job.update({"status": "error", "message": safe_error, "error": safe_error})
            else:
                with self._jobs_lock:
                    self.jobs[job_id].update({"status": "done", "message": "Gotowe.", "progress": 100, "result": result})
            finally:
                if project_id:
                    with self._jobs_lock:
                        if self.active_project_jobs.get(project_id) == job_id:
                            self.active_project_jobs.pop(project_id, None)

        threading.Thread(target=worker, name=f"creator-{label[:20]}", daemon=True).start()
        return job_id

    def job(self, job_id: str) -> dict[str, Any]:
        with self._jobs_lock:
            if job_id not in self.jobs:
                raise ValueError("Nie znaleziono zadania.")
            return dict(self.jobs[job_id])

    def create_project(self, payload: dict[str, Any]) -> tuple[str, str]:
        source = payload.get("source_dir")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Wybierz folder ze zdjęciami.")
        source_path = Path(source).expanduser().resolve(strict=True)
        if not source_path.is_dir():
            raise ValueError("Wybrany folder ze zdjęciami nie istnieje.")
        legacy_form = "project_name" not in payload
        name = payload.get("project_name") if not legacy_form else payload.get("title")
        name = name or source_path.name or "Nowy film"
        if not isinstance(name, str) or len(name) > 120:
            raise ValueError("Nazwa projektu jest za długa.")
        base = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip(), flags=re.ASCII).strip("._-") or "film"
        base = base[:70]
        project_id = base
        counter = 2
        while (self.project_root / project_id).exists():
            project_id = f"{base}-{counter}"
            counter += 1
        project_dir = self.project_root / project_id
        project_dir.mkdir(parents=True, exist_ok=False)
        initial = dict(payload)
        if legacy_form:
            initial["project_name"] = name.strip()
            initial["title"] = payload.get("subtitle", "") or ""
            initial["subtitle"] = ""
        else:
            initial["project_name"] = name.strip()
        initial["source_dir"] = str(source_path)
        state = _clean_state(initial)

        def scan(update: Callable[[int, int, str], None]) -> dict[str, Any]:
            from .project_scan import scan_project
            manifest = scan_project(
                source_path, project_id, project_dir=project_dir,
                progress_callback=update,
            )
            self._save_state(project_dir, state)
            return {"photo_count": manifest["summary"]["photo_count"], "project_id": project_id}

        return project_id, self._start_job("Skanuję zdjęcia i tworzę podglądy…", scan, project_id=project_id)

    def _facts_path(self, folder: Path) -> Path | None:
        notes = folder / "user_notes.txt"
        return notes if notes.is_file() and notes.read_text(encoding="utf-8").strip() else None

    def start_ai_job(self, project_id: str, action: str, payload: dict[str, Any]) -> str:
        folder = self._project_dir(project_id)
        state = self._state(folder)
        if action == "prepare":
            def do_prepare(update):
                import io
                from .ai.pipeline import run_concepts, run_describe
                output = io.StringIO()
                set_phase = getattr(update, "set_phase", lambda _phase: None)
                set_phase("describe")
                described = run_describe(
                    project_id, project_dir=folder, config_path=self.config_path,
                    execute=True, stream=output, progress_callback=update,
                )
                completed = int(described.get("completed_count", 0))
                total = completed + int(described.get("skipped_count", 0))
                if total:
                    update(completed, total, f"Analiza zdjęć: zapisano {completed} z {total}; przygotowuję pomysły.")
                if described.get("skipped_count", 0):
                    remaining = int(described["skipped_count"])
                    raise RuntimeError(f"Analiza nie ukończyła {remaining} zdjęć. Wznów ją, aby dokończyć opisy przed pomysłami.")
                set_phase("concepts")
                update(total or 1, total or 1, "Analiza zdjęć gotowa. Przygotowuję trzy pomysły na opowieść…")
                concepts_path = folder / "story_concepts.json"
                if concepts_path.is_file():
                    concepts_doc = self._read_json(concepts_path, "pomysłów na opowieść")
                else:
                    run_concepts(
                        project_id, facts_path=self._facts_path(folder), config_path=self.config_path,
                        project_dir=folder, ordering_mode=state.get("ordering_mode", "auto"),
                        focus_person=state.get("focus_person"), narrator_mode=state.get("narrator_mode", "auto"),
                        participants=state.get("credit_people", ""), execute=True, stream=io.StringIO(),
                    )
                    concepts_doc = self._read_json(concepts_path, "pomysłów na opowieść")
                return {"concepts": concepts_doc, "completed_count": completed, "total_count": total}
            return self._start_job("Analizuję zdjęcia, a potem przygotuję pomysły…", do_prepare, project_id=project_id)
        if action == "describe":
            def do_describe(update):
                from .ai.pipeline import run_describe
                output = __import__("io").StringIO()
                result = run_describe(
                    project_id, project_dir=folder, config_path=self.config_path,
                    execute=True, stream=output,
                    progress_callback=update,
                )
                return {"completed_count": result.get("completed_count", 0), "log": output.getvalue()[-1000:]}
            return self._start_job("Opisuję wybrane zdjęcia…", do_describe, project_id=project_id)
        if action == "concepts":
            def do_concepts(_update):
                from .ai.pipeline import run_concepts
                result = run_concepts(
                    project_id, facts_path=self._facts_path(folder), config_path=self.config_path,
                    project_dir=folder, ordering_mode=payload.get("ordering_mode", state.get("ordering_mode", "auto")),
                    focus_person=payload.get("focus_person", state.get("focus_person")),
                    narrator_mode=payload.get("narrator_mode", state.get("narrator_mode", "auto")),
                    participants=payload.get("participants", state.get("credit_people", "")),
                    execute=True, force=bool(payload.get("force")), stream=__import__("io").StringIO(),
                )
                return json.loads((folder / "story_concepts.json").read_text(encoding="utf-8"))
            return self._start_job("Przygotowuję trzy różne pomysły…", do_concepts, project_id=project_id)
        if action == "storyboard":
            def do_storyboard(_update):
                from .ai.pipeline import run_storyboard
                result = run_storyboard(
                    project_id, facts_path=self._facts_path(folder), config_path=self.config_path,
                    project_dir=folder, concept=payload.get("concept"), answers=payload.get("answers"),
                    feedback=payload.get("feedback"), pace=payload.get("pace", state.get("pace")),
                    ordering_mode=payload.get("ordering_mode", state.get("ordering_mode", "auto")),
                    focus_person=payload.get("focus_person", state.get("focus_person")),
                    narrator_mode=payload.get("narrator_mode", state.get("narrator_mode", "auto")),
                    participants=payload.get("participants", state.get("credit_people", "")),
                    min_scenes=payload.get("min_scenes", state.get("min_scenes", 25)),
                    max_scenes=payload.get("max_scenes", state.get("max_scenes", 35)),
                    execute=True, force=bool(payload.get("feedback") or payload.get("force")), stream=__import__("io").StringIO(),
                )
                storyboard_doc = self._read_json(folder / "storyboard.json", "scenariusza")
                storyboard_doc["title"] = payload.get("title") or storyboard_doc.get("title") or state.get("title") or project_id
                concept_id = payload.get("concept")
                concepts_path = folder / "story_concepts.json"
                if concept_id is not None and concepts_path.is_file():
                    try:
                        concepts_doc = self._read_json(concepts_path, "pomysłów na opowieść")
                        concept = next((item for item in concepts_doc.get("concepts", []) if isinstance(item, dict) and item.get("id") == concept_id), None)
                        if concept and isinstance(concept.get("working_title"), str):
                            storyboard_doc["concept_title"] = concept["working_title"][:200]
                    except (OSError, ValueError, json.JSONDecodeError):
                        pass
                self.save_storyboard(project_id, storyboard_doc)
                return {"scene_count": result.get("scene_count", 0)}
            return self._start_job("Układam scenariusz…", do_storyboard, project_id=project_id)
        if action == "render":
            profile = payload.get("profile", "draft")
            if not isinstance(profile, str) or profile not in {"draft", "final"}:
                raise ValueError("Wybierz jedną z jakości filmu.")
            def do_render(update):
                self._write_project_render_files(folder, state)
                from .render import run_render
                result = run_render(
                    project_id, project_dir=folder,
                    config_path=folder / "creator_render_config.yaml",
                    profile=profile, music_path=state.get("music_path") or None,
                    credits_path=folder / "credits.yaml" if state.get("include_credits", True) else None,
                    include_credits=state.get("include_credits", True),
                    force=True, progress_callback=update,
                )
                path = Path(result["output"])
                self.last_rendered_outputs[project_id] = path.name
                self._write_text_atomic(folder / ".creator_last_output", path.name)
                return {"output_name": path.name, "size_bytes": path.stat().st_size, "duration_s": result["duration_s"]}
            return self._start_job("Przygotowuję render filmu…", do_render, project_id=project_id)


    def start_models_job(self) -> str:
        def list_models(_update):
            from .ai.pipeline import run_list_models
            models = run_list_models(stream=__import__('io').StringIO())
            return {"models": [{"name": normalize_model_name(name), "display_name": display} for name, display, _inp, _out in models]}
        return self._start_job("Pobieram listę modeli…", list_models)

    def start_dialog(self, mode: str) -> str:
        if mode not in {"folder", "music"}:
            raise ValueError("Nieznany rodzaj wyboru pliku.")
        def choose(_update):
            script = (
                "import tkinter as tk\nfrom tkinter import filedialog\n"
                "root=tk.Tk(); root.withdraw(); root.attributes('-topmost', True)\n"
                + ("p=filedialog.askdirectory()" if mode == "folder" else "p=filedialog.askopenfilename(filetypes=[('Muzyka','*.mp3 *.wav *.m4a *.aac *.flac'),('Wszystkie pliki','*.*')])")
                + "\nroot.destroy(); print(p)\n"
            )
            completed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=180)
            chosen = completed.stdout.strip().splitlines()[-1] if completed.stdout.strip() else ""
            return {"path": chosen, "name": Path(chosen).name if chosen else ""}
        return self._start_job("Otwieram okno wyboru…", choose)

    def download_video(self, project_id: str, preferred_profile: str | None = None) -> tuple[Path, str]:
        if preferred_profile is not None and preferred_profile not in {"draft", "final"}:
            raise ValueError("Wybierz jedną z jakości filmu.")
        folder = self._project_dir(project_id)
        output_name = self._project_output(project_id, preferred_profile)
        if not output_name:
            raise ValueError("Nie znaleziono wyrenderowanego filmu w projekcie.")
        output = folder / output_name
        if output.is_symlink() or not output.is_file():
            raise ValueError("Nie znaleziono bezpiecznego pliku filmu.")
        storyboard_path = folder / "storyboard.json"
        try:
            title = self._read_json(storyboard_path, "scenariusza").get("title")
        except (ValueError, OSError, json.JSONDecodeError):
            title = None
        title = title or self._state(folder).get("project_name") or project_id
        title_text = str(title).translate(str.maketrans({"Ł": "L", "ł": "l"}))
        ascii_title = unicodedata.normalize("NFKD", title_text).encode("ascii", "ignore").decode("ascii")
        safe_title = re.sub(r"[^A-Za-z0-9._-]+", "-", ascii_title).strip("._-")[:80] or "film"
        return output, f"{safe_title}.mp4"

    def open_project_folder(self, project_id: str, preferred_profile: str | None = None) -> str | None:
        folder = self._project_dir(project_id)
        selected_output = self._project_output(project_id, preferred_profile)
        target = folder / selected_output if selected_output else None
        try:
            if target and sys.platform == "win32":
                subprocess.Popen(["explorer.exe", "/select,", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif target and sys.platform == "darwin":
                subprocess.Popen(["open", "-R", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                self.open_project_path(project_id)
        except (FileNotFoundError, OSError):
            # If selecting/opening the rendered file fails, show the project
            # directory itself instead of surfacing a stale output-path error.
            self.open_project_path(project_id)
        return selected_output

    def open_project_path(self, project_id: str, filename: str | None = None) -> None:
        folder = self._project_dir(project_id)
        target = folder if filename is None else folder / filename
        if filename is not None and (Path(filename).name != filename or not filename.endswith(".mp4")):
            raise ValueError("Nieprawidłowy plik filmu.")
        resolved = target.resolve(strict=True)
        if resolved != folder and resolved.parent != folder:
            raise ValueError("Nieprawidłowa ścieżka filmu.")
        if sys.platform == "win32":
            os.startfile(str(resolved))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(resolved)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(["xdg-open", str(resolved)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def create_server(app: CreatorApp, host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    if host not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("Kreator może nasłuchiwać wyłącznie na komputerze lokalnym.")
    token = secrets.token_urlsafe(24)

    class Handler(BaseHTTPRequestHandler):
        server_version = "TravelPhotoCreator/1.0"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:
            # Paths can contain local names; avoid logging requests and credentials.
            return

        def send_bytes(self, status: int, data: bytes, content_type: str = "application/json; charset=utf-8", *, set_creator_cookie: bool = False) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data: blob:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'")
            if set_creator_cookie:
                self.send_header("Set-Cookie", f"CreatorToken={token}; Path=/; HttpOnly; SameSite=Strict; Max-Age=86400")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def json_response(self, status: int, payload: Any) -> None:
            self.send_bytes(status, json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))

        def body(self) -> dict[str, Any]:
            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise ValueError("Nieprawidłowe żądanie.") from exc
            if length < 0 or length > 1024 * 1024:
                raise ValueError("Wysłane dane są za duże.")
            data = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("Nieprawidłowe dane formularza.")
            return data

        def valid_host(self) -> bool:
            host_header = self.headers.get("Host", "")
            try:
                parsed = urlsplit("http://" + host_header)
                return parsed.hostname in {"localhost", "127.0.0.1", "::1"} and parsed.port == self.server.server_port
            except ValueError:
                return False

        def authorized(self) -> bool:
            supplied = self.headers.get("X-Creator-Token", "")
            origin = self.headers.get("Origin")
            same_origin = origin is None or (urlsplit(origin).scheme == "http" and urlsplit(origin).netloc.casefold() == self.headers.get("Host", "").casefold())
            cookie_token = ""
            try:
                cookies = SimpleCookie(self.headers.get("Cookie", ""))
                cookie_token = cookies.get("CreatorToken").value if cookies.get("CreatorToken") else ""
            except Exception:
                pass
            supplied = supplied or cookie_token
            return self.valid_host() and same_origin and secrets.compare_digest(supplied, token) and self.client_address[0] in {"127.0.0.1", "::1"}

        def do_GET(self) -> None:
            if not self.valid_host():
                self.json_response(421, {"error": "Otwórz Kreator pod lokalnym adresem podanym w oknie programu."})
                return
            parsed = urlsplit(self.path)
            path = unquote(parsed.path)
            if path == "/" :
                self.send_bytes(200, render_page(token), "text/html; charset=utf-8", set_creator_cookie=True)
                return
            if not self.authorized():
                self.json_response(403, {"error": "Odśwież stronę Kreatora i spróbuj ponownie."})
                return
            try:
                if re.fullmatch(r"/api/projects/[^/]+/download", path):
                    project_id = path.split("/")[3]
                    profile_values = parse_qs(parsed.query).get("profile", ["draft"])
                    profile = profile_values[0]
                    download_path, filename = app.download_video(project_id, profile)
                    quoted = filename.replace('"', "")
                    self.send_response(200)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Disposition", f'attachment; filename="{quoted}"; filename*=UTF-8\'\'{quote(filename)}')
                    self.send_header("Content-Length", str(download_path.stat().st_size))
                    self.end_headers()
                    with download_path.open("rb") as handle:
                        while chunk := handle.read(1024 * 1024):
                            self.wfile.write(chunk)
                    return
                if path == "/api/projects":
                    result = {"projects": app.list_projects()}
                elif path.startswith("/api/jobs/"):
                    result = app.job(path.rsplit("/", 1)[1])
                elif path == "/api/settings":
                    result = app.settings()
                elif re.fullmatch(r"/api/project/[^/]+", path):
                    project_id = path.split("/")[3]
                    result = app.project(project_id)
                elif re.fullmatch(r"/api/project/[^/]+/storyboard-preview", path):
                    project_id = path.split("/")[3]
                    self.send_bytes(200, app.storyboard_preview(project_id).encode("utf-8"), "text/html; charset=utf-8")
                    return
                elif re.fullmatch(r"/api/projects/[^/]+/preview/[0-9a-f]{12}", path):
                    _api, _projects, project_id, _preview, photo_id = path.strip("/").split("/")
                    self.send_bytes(200, app.thumbnail(project_id, photo_id), "image/jpeg")
                    return
                elif re.fullmatch(r"/api/projects/[^/]+/original/[0-9a-f]{12}", path):
                    _api, _projects, project_id, _original, photo_id = path.strip("/").split("/")
                    original = app.original_photo_path(project_id, photo_id)
                    self.send_bytes(200, original.read_bytes(), mimetypes.guess_type(original.name)[0] or "application/octet-stream")
                    return
                elif re.fullmatch(r"/api/project/[^/]+/thumb/[0-9a-f]{12}", path):
                    _api, _project, project_id, _thumb, photo_id = path.strip("/").split("/")
                    self.send_bytes(200, app.thumbnail(project_id, photo_id), "image/jpeg")
                    return
                elif re.fullmatch(r"/api/project/[^/]+/alternatives/[0-9a-f]{12}", path):
                    _api, _project, project_id, _alt, photo_id = path.strip("/").split("/")
                    query_values = parse_qs(parsed.query).get("query", [""])
                    alternatives = app.alternatives(project_id, photo_id, query=query_values[0])
                    result = {"photos": alternatives["same_moment"], "similar_photos": alternatives["similar"]}
                elif re.fullmatch(r"/api/project/[^/]+/photos", path):
                    project_id = path.split("/")[3]
                    result = app.photo_groups(project_id)
                else:
                    self.json_response(404, {"error": "Nie znaleziono tej strony."})
                    return
                self.json_response(200, result)
            except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self.json_response(400, {"error": str(exc)[:1000]})

        def do_POST(self) -> None:
            if not self.valid_host():
                self.json_response(421, {"error": "Otwórz Kreator pod lokalnym adresem podanym w oknie programu."})
                return
            if not self.authorized():
                self.json_response(403, {"error": "Odśwież stronę Kreatora i spróbuj ponownie."})
                return
            path = unquote(urlsplit(self.path).path)
            try:
                data = self.body()
                if path == "/api/projects":
                    project_id, job_id = app.create_project(data)
                    result = {"project_id": project_id, "job_id": job_id}
                elif path == "/api/settings":
                    result = app.save_settings(data)
                elif path == "/api/settings/models":
                    result = {"job_id": app.start_models_job()}
                elif path == "/api/dialog":
                    result = {"job_id": app.start_dialog(data.get("mode", ""))}
                elif re.fullmatch(r"/api/project/[^/]+/state", path):
                    project_id = path.split("/")[3]
                    result = {"state": app.save_project_state(project_id, data)}
                elif re.fullmatch(r"/api/project/[^/]+/scene", path):
                    project_id = path.split("/")[3]
                    result = app.edit_scene(project_id, data)
                elif re.fullmatch(r"/api/project/[^/]+/(prepare|describe|concepts|storyboard|render)", path):
                    parts = path.strip("/").split("/")
                    result = {"job_id": app.start_ai_job(parts[2], parts[3], data)}
                elif re.fullmatch(r"/api/projects/[^/]+/open-original", path):
                    project_id = path.split("/")[3]
                    app.open_original_photo(project_id, data.get("photo_id", ""))
                    result = {"opened": True}
                elif re.fullmatch(r"/api/project/[^/]+/open-(video|folder)", path):
                    parts = path.strip("/").split("/")
                    project_id = parts[2]
                    profile = data.get("profile", "draft")
                    if not isinstance(profile, str) or profile not in {"draft", "final"}:
                        raise ValueError("Wybierz jedną z jakości filmu.")
                    if parts[3] == "open-folder":
                        output_name = app.open_project_folder(project_id, profile)
                    else:
                        output_name = app._project_output(project_id, profile)
                        if not output_name:
                            raise ValueError("Nie znaleziono wyrenderowanego filmu w folderze projektu.")
                        app.open_project_path(project_id, output_name)
                    result = {"opened": True, "output_name": output_name}
                else:
                    self.json_response(404, {"error": "Nie znaleziono tej czynności."})
                    return
                self.json_response(200, result)
            except ProjectBusyError as exc:
                self.json_response(409, {"error": str(exc)})
            except (OSError, ValueError, KeyError, json.JSONDecodeError, ImportError) as exc:
                self.json_response(400, {"error": str(exc)[:1000]})

    server = ThreadingHTTPServer((host, port), Handler)
    server.creator_token = token  # type: ignore[attr-defined]
    server.creator_app = app  # type: ignore[attr-defined]
    return server


def creator_main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="photo-inventory creator", description="Uruchamia lokalny Kreator filmów z podróży.")
    parser.add_argument("--host", default="127.0.0.1", help="Adres lokalny (wyłącznie loopback).")
    parser.add_argument("--port", type=int, default=8765, help="Port HTTP; 0 wybiera wolny port.")
    parser.add_argument("--no-browser", action="store_true", help="Nie otwieraj automatycznie przeglądarki.")
    args = parser.parse_args(argv)
    try:
        server = create_server(CreatorApp(), args.host, args.port)
    except (OSError, ValueError) as exc:
        print(f"Nie udało się uruchomić Kreatora: {exc}", file=sys.stderr)
        return 2
    address, port = server.server_address[:2]
    url = f"http://127.0.0.1:{port}/"
    print(f"Kreator działa lokalnie: {url}")
    print("To okno pozostaw otwarte. Zatrzymaj Kreator, naciskając Ctrl+C.")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        print("\nZamykanie Kreatora…")
    finally:
        server.server_close()
    return 0
