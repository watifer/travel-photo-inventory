"""Loopback-only browser UI and JSON API for the local gallery."""
from __future__ import annotations

import json
import secrets
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .gallery import GalleryStore


_PAGE = r"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'self'; img-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'">
<title>Galeria podróży</title><style>
:root{color-scheme:light;--ink:#182230;--muted:#5b6878;--line:#d5dde6;--bg:#f3f6f8;--accent:#155d82;--good:#176b42;--warn:#885b00;--bad:#9b2c2c}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
header{background:#fff;border-bottom:1px solid var(--line);padding:18px 22px;position:sticky;top:0;z-index:5}h1{font-size:1.35rem;margin:0 0 4px}.sub{color:var(--muted);font-size:.9rem}
main{max-width:1500px;margin:auto;padding:18px}.panel{background:#fff;border:1px solid var(--line);border-radius:12px;padding:14px;margin-bottom:14px}.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:12px;align-items:end}.field{display:flex;flex-direction:column;gap:4px}.field label,.label-caption{font-size:.84rem;font-weight:650;color:#344256}.field select,.field input[type=search],.zone-label,.note{font:inherit;border:1px solid #aebbc9;border-radius:7px;padding:8px;background:#fff;color:var(--ink);min-width:0}.field input[type=range]{width:100%}.range-line{display:flex;justify-content:space-between;gap:8px;align-items:center}.range-value{font-variant-numeric:tabular-nums;font-weight:700}.checkbox{display:flex;gap:8px;align-items:center;min-height:38px}.summary{font-weight:700;margin:0 0 10px}.help{color:var(--muted);font-size:.86rem;margin:6px 0 0}.status{font-weight:700}.status.saved{color:var(--good)}.status.saving{color:var(--warn)}.status.error{color:var(--bad)}
.zones{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}.zone{border:1px solid var(--line);border-radius:9px;padding:10px;min-width:0}.zone-title{font-weight:700}.zone-meta{color:var(--muted);font-size:.84rem;margin:3px 0 8px}.zone-label{width:100%}.visit-label{font:inherit;border:1px solid #aebbc9;border-radius:7px;padding:7px;background:#fff;color:var(--ink);width:min(100%,280px)}.zone-conflict{color:var(--warn);font-size:.82rem}.zone details{font-size:.8rem;color:var(--muted);margin-top:6px}.visit{margin:16px 0}.visit-head{display:flex;flex-wrap:wrap;gap:8px;align-items:baseline;border-bottom:1px solid var(--line);padding:8px 2px;margin-bottom:10px}.visit-head h2{font-size:1rem;margin:0}.visit-meta{color:var(--muted);font-size:.86rem}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(235px,1fr));gap:12px}.photo{background:#fff;border:1px solid var(--line);border-radius:10px;overflow:hidden;min-width:0}.photo[data-decision=keep]{border-top:4px solid #288354}.photo[data-decision=maybe]{border-top:4px solid #d19a19}.photo[data-decision=reject]{border-top:4px solid #ba4646}.photo img{display:block;width:100%;height:190px;object-fit:contain;background:#e7ecf1}.no-preview{height:190px;display:grid;place-items:center;background:#e7ecf1;color:var(--muted)}.details{padding:10px}.filename{font-weight:700;overflow-wrap:anywhere}.relative{font-size:.82rem;color:var(--muted);overflow-wrap:anywhere;margin:3px 0}.meta{font-size:.82rem;margin:5px 0}.decision-row{display:flex;gap:5px;flex-wrap:wrap;margin:9px 0}.decision-row button,.more{border:1px solid #adbac8;border-radius:6px;background:#fff;padding:6px 9px;cursor:pointer}.decision-row button[aria-pressed=true]{background:#155d82;color:#fff;border-color:#155d82}.note{width:100%;min-height:58px;resize:vertical}.save-line{min-height:1.3em;font-size:.78rem;color:var(--muted)}.photo details{font-size:.8rem;color:var(--muted)}.more{display:block;margin:16px auto;padding:9px 18px}.empty{padding:20px;text-align:center;color:var(--muted)}.hidden{display:none!important}
@media(max-width:650px){header{position:static}.grid{grid-template-columns:repeat(auto-fill,minmax(180px,1fr))}.photo img,.no-preview{height:155px}}
</style></head><body><header><h1 id="title">Lokalna galeria</h1><div class="sub">Źródło tylko do odczytu · lokalny zapis decyzji · bez połączeń zewnętrznych</div></header>
<main><section class="panel"><p class="summary" id="summary">Wczytywanie indeksu…</p><div class="controls">
<div class="field"><label for="dayFilter">Dzień EXIF</label><select id="dayFilter"><option value="all">Wszystkie dni</option></select></div>
<div class="field"><label for="zoneFilter">Strefa</label><select id="zoneFilter"><option value="all">Wszystkie strefy</option><option value="unlocated">Bez GPS</option></select></div>
<div class="field"><label for="zoneMode">Filtr strefy</label><select id="zoneMode"><option value="only">Pokaż tylko wybraną</option><option value="hide">Ukryj wybraną</option></select></div>
<div class="field"><label for="decisionFilter">Decyzja</label><select id="decisionFilter"><option value="all">Wszystkie decyzje</option><option>undecided</option><option>keep</option><option>maybe</option><option>reject</option></select></div>
<div class="field"><label for="search">Szukaj nazwy/ścieżki</label><input id="search" type="search" autocomplete="off"></div>
<div class="field"><label for="proximityZone">Strefa odniesienia (np. Hotel)</label><select id="proximityZone"><option value="">Wyłącz filtr odległości</option></select></div>
<div class="field"><div class="range-line"><label for="hotelRadius">Promień ukrywania</label><span class="range-value" id="hotelRadiusValue"></span></div><input id="hotelRadius" type="range" min="100" max="2000" step="50"></div>
<div class="field"><div class="range-line"><label for="zoneRadius">Promień grupowania stref</label><span class="range-value" id="zoneRadiusValue"></span></div><input id="zoneRadius" type="range" min="100" max="1000" step="50"></div>
<div class="field"><div class="range-line"><label for="visitGap">Przerwa nowej wizyty</label><span class="range-value" id="visitGapValue"></span></div><input id="visitGap" type="range" min="15" max="240" step="15"></div>
<label class="checkbox"><input id="hideNear" type="checkbox">Ukryj zdjęcia w promieniu od wybranej strefy</label>
</div><p class="help">Zmiana promienia strefy przelicza grupy. Zdjęcia bez GPS pozostają widoczne przy filtrze odległości, bo ich dystansu nie da się ustalić. Bloki bez GPS można nazwać ręcznie w nagłówku wizyty — etykieta obejmie cały blok. Godziny pochodzą z EXIF; strefa czasowa nie jest dopowiadana.</p>
<div id="saveStatus" class="status saved" aria-live="polite">Wczytywanie…</div></section>
<section class="panel"><h2 style="margin:0 0 10px;font-size:1.05rem">Strefy / przystanki</h2><div id="zones" class="zones"></div><p class="help">Ta sama lokalizacja może pojawić się w osobnych blokach czasu i dniach, ale zachowuje wspólną etykietę. Sugestia „możliwa baza” oznacza tylko powracającą strefę — nazwę ustalasz ręcznie.</p></section>
<section id="timeline"></section><button id="more" class="more hidden" type="button">Pokaż kolejne zdjęcia</button><div id="empty" class="empty hidden">Brak zdjęć pasujących do filtrów.</div></main>
<script>
const TOKEN = __TOKEN__;
let data = null;
let pageLimit = 120;
const timers = new Map();
const $ = (id) => document.getElementById(id);
function setStatus(text, kind='saved'){const el=$('saveStatus');el.textContent=text;el.className='status '+kind;}
async function api(path, body){
  const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json','X-Gallery-Token':TOKEN},body:JSON.stringify(body),cache:'no-store'});
  const result=await response.json();if(!response.ok)throw new Error(result.error||'Błąd zapisu');return result;
}
function zoneById(id){return data.zones.find(z=>z.zone_id===id);}
function option(select,value,label){const item=document.createElement('option');item.value=value;item.textContent=label;select.appendChild(item);}
function setupControls(){
  $('title').textContent='Galeria — '+data.trip_id;
  const day=$('dayFilter');const oldDay=day.value||'all';day.replaceChildren();option(day,'all','Wszystkie dni');
  [...new Set(data.photos.map(p=>p.capture_day).filter(Boolean))].sort().forEach(d=>option(day,d,d));option(day,'undated','Bez daty EXIF');
  day.value=[...day.options].some(o=>o.value===oldDay)?oldDay:'all';
  const zone=$('zoneFilter');const oldZone=zone.value||'all';zone.replaceChildren();option(zone,'all','Wszystkie strefy');option(zone,'unlocated','Bez GPS');
  const proximity=$('proximityZone');const oldProximity=data.settings.proximity_zone_id||'';proximity.replaceChildren();option(proximity,'','Wyłącz filtr odległości');
  data.zones.forEach((z,index)=>{
    const title=z.label||`Strefa ${index+1}`;const label=`${title} · ${z.photo_count} zdjęć`;
    option(zone,z.zone_id,label);option(proximity,z.zone_id,label);
  });
  zone.value=[...zone.options].some(o=>o.value===oldZone)?oldZone:'all';
  proximity.value=[...proximity.options].some(o=>o.value===oldProximity)?oldProximity:'';
  $('hotelRadius').value=data.settings.hotel_radius_m;
  $('zoneRadius').value=data.settings.zone_radius_m;
  $('visitGap').value=data.settings.visit_gap_minutes;
  updateRangeLabels();
}
function updateRangeLabels(){ $('hotelRadiusValue').textContent=$('hotelRadius').value+' m';$('zoneRadiusValue').textContent=$('zoneRadius').value+' m';$('visitGapValue').textContent=$('visitGap').value+' min'; }
function renderZones(){
  const container=$('zones');container.replaceChildren();
  data.zones.forEach((zone,index)=>{
    const card=document.createElement('div');card.className='zone';
    const title=document.createElement('div');title.className='zone-title';title.textContent=`Strefa ${index+1} · ${zone.photo_count} zdjęć`;
    const meta=document.createElement('div');meta.className='zone-meta';meta.textContent=`${zone.day_count} dni · ${zone.visit_count} wizyt${zone.suggestion?' · '+zone.suggestion:''}`;
    const input=document.createElement('input');input.className='zone-label';input.maxLength=80;input.placeholder='Nadaj etykietę, np. Hotel';input.value=zone.label||'';input.setAttribute('aria-label',`Etykieta strefy ${index+1}`);
    input.addEventListener('change',async()=>{try{setStatus('Zapisywanie etykiety…','saving');const result=await api('/api/zone/'+encodeURIComponent(zone.zone_id),{label:input.value});data=result.data;setupControls();renderAll();setStatus('Etykieta zapisana');}catch(e){setStatus(e.message,'error');}});
    if(zone.label_conflict&&zone.label_conflict.length){const conflict=document.createElement('div');conflict.className='zone-conflict';conflict.textContent='Konflikt etykiet po zmianie grupowania: '+zone.label_conflict.join(', ')+'. Wpisz etykietę, aby ustawić ją dla całej strefy.';card.appendChild(conflict);}
    const coords=document.createElement('details');const sum=document.createElement('summary');sum.textContent='Szczegóły GEO (lokalnie)';const coordText=document.createElement('span');coordText.textContent=`Środek: ${zone.center_lat.toFixed(5)}, ${zone.center_lon.toFixed(5)} · promień grupowania ${data.settings.zone_radius_m} m`;coords.append(sum,coordText);
    card.append(title,meta,input,coords);container.appendChild(card);
  });
  if(!data.zones.length){const empty=document.createElement('div');empty.className='empty';empty.textContent='Nie znaleziono zdjęć z poprawnym GPS. Zdjęcia bez GPS są poniżej w grupie „Bez GPS”.';container.appendChild(empty);}
}
function passesFilters(p){
  const day=$('dayFilter').value; if(day==='undated'&&p.capture_day)return false;if(day!=='all'&&day!=='undated'&&p.capture_day!==day)return false;
  const zone=$('zoneFilter').value;const mode=$('zoneMode').value;
  if(zone==='unlocated'){
    const isUnlocated=!p.zone_id;
    if(mode==='only'&&!isUnlocated)return false;
    if(mode==='hide'&&isUnlocated)return false;
  }
  if(zone!=='all'&&zone!=='unlocated'&&mode==='only'&&p.zone_id!==zone)return false;
  if(zone!=='all'&&zone!=='unlocated'&&mode==='hide'&&p.zone_id===zone)return false;
  const decision=$('decisionFilter').value;if(decision!=='all'&&p.decision!==decision)return false;
  const query=$('search').value.trim().toLocaleLowerCase();if(query&&!`${p.file_name} ${p.relative_path}`.toLocaleLowerCase().includes(query))return false;
  if($('hideNear').checked&&$('proximityZone').value&&p.distance_to_filter_zone_m!==null&&p.distance_to_filter_zone_m<=Number($('hotelRadius').value))return false;
  return true;
}
function createCard(photo,visit){
  const article=document.createElement('article');article.className='photo';article.dataset.decision=photo.decision;article.dataset.photoId=photo.photo_id;
  const img=document.createElement('img');img.loading='lazy';img.decoding='async';img.alt='Miniatura: '+photo.file_name;img.src='/thumb/'+encodeURIComponent(photo.photo_id);img.onerror=()=>{const fallback=document.createElement('div');fallback.className='no-preview';fallback.textContent='Podgląd niedostępny';img.replaceWith(fallback);};article.appendChild(img);
  const details=document.createElement('div');details.className='details';
  const file=document.createElement('div');file.className='filename';file.textContent=photo.file_name;details.appendChild(file);
  const path=document.createElement('div');path.className='relative';path.textContent=photo.relative_path;details.appendChild(path);
  const zone=photo.zone_id?zoneById(photo.zone_id):null;const zoneText=zone?(zone.label||`Strefa ${data.zones.findIndex(z=>z.zone_id===zone.zone_id)+1}`):(visit?.label||'Bez GPS');
  const meta=document.createElement('div');meta.className='meta';const dateText=photo.date||'brak daty EXIF';const timeZone=photo.timezone?` · offset EXIF ${photo.timezone}`:'';meta.textContent=`${dateText}${timeZone} · ${zoneText}`;details.appendChild(meta);
  if(photo.read_status!=='ok'){const warning=document.createElement('div');warning.className='zone-conflict';warning.textContent='Ograniczenie odczytu: '+(photo.read_error||photo.read_status);details.appendChild(warning);}
  const buttons=document.createElement('div');buttons.className='decision-row';
  for(const decision of ['keep','maybe','reject','undecided']){const button=document.createElement('button');button.type='button';button.textContent=decision;button.setAttribute('aria-pressed',String(photo.decision===decision));button.addEventListener('click',async()=>{try{setStatus('Zapisywanie decyzji…','saving');await api('/api/photo/'+encodeURIComponent(photo.photo_id),{decision});photo.decision=decision;article.dataset.decision=decision;buttons.querySelectorAll('button').forEach(b=>b.setAttribute('aria-pressed',String(b.textContent===decision)));status.textContent='Zapisano';status.className='save-line';setStatus('Zapisano');}catch(e){setStatus(e.message,'error');}});buttons.appendChild(button);}
  details.appendChild(buttons);
  const note=document.createElement('textarea');note.className='note';note.maxLength=2000;note.placeholder='Krótka notatka kontekstowa';note.value=photo.note||'';note.setAttribute('aria-label','Notatka do '+photo.file_name);details.appendChild(note);
  const status=document.createElement('div');status.className='save-line';status.setAttribute('aria-live','polite');status.textContent='Zapisano';details.appendChild(status);
  const saveNoteNow=async()=>{const old=timers.get(photo.photo_id);if(old){clearTimeout(old);timers.delete(photo.photo_id);}if(note.value===(photo.note||'')){status.textContent='Zapisano';return;}try{status.textContent='Zapisywanie…';await api('/api/photo/'+encodeURIComponent(photo.photo_id),{note:note.value});photo.note=note.value;status.textContent='Zapisano';}catch(e){status.textContent='Błąd zapisu: '+e.message;}};
  note.addEventListener('input',()=>{status.textContent='Oczekiwanie na zapis…';const old=timers.get(photo.photo_id);if(old)clearTimeout(old);const timer=setTimeout(saveNoteNow,450);timers.set(photo.photo_id,timer);});
  note.addEventListener('blur',saveNoteNow);
  const geo=document.createElement('details');const geoSummary=document.createElement('summary');geoSummary.textContent='Dane GPS (lokalnie)';const geoText=document.createElement('span');if(photo.gps.status==='obecne'){geoText.textContent=`${photo.gps.latitude_decimal_degrees.toFixed(6)}, ${photo.gps.longitude_decimal_degrees.toFixed(6)}`;}else{geoText.textContent=photo.gps.status==='częściowe'?'Niepełne współrzędne EXIF':'Brak współrzędnych EXIF';}geo.append(geoSummary,geoText);details.appendChild(geo);
  article.appendChild(details);return article;
}
function renderTimeline(){
  const container=$('timeline');container.replaceChildren();
  const visible=data.photos.filter(passesFilters).sort((a,b)=>(a.capture_sort||'9999').localeCompare(b.capture_sort||'9999')||a.relative_path.localeCompare(b.relative_path));$('summary').textContent=`Zdjęcia: ${data.summary.photo_count} · z GPS: ${data.summary.gps_count} · bez GPS: ${data.summary.missing_gps_count} · strefy: ${data.summary.zone_count} · widoczne: ${visible.length}`;
  const visitsById=new Map(data.visits.map(v=>[v.visit_id,v]));const groups=new Map();
  for(const photo of visible){const key=photo.visit_id||`undated|${photo.zone_id||'unlocated'}`;if(!groups.has(key))groups.set(key,[]);groups.get(key).push(photo);}
  let rendered=0;const max=pageLimit;
  for(const [visitId,photos] of groups){
    if(rendered>=max)break;
    const visit=visitsById.get(visitId);
    const zone=photos[0].zone_id?zoneById(photos[0].zone_id):null;
    const section=document.createElement('section');section.className='visit';
    const head=document.createElement('div');head.className='visit-head';
    const h=document.createElement('h2');h.textContent=visit?.day||'Bez daty EXIF';
    const label=zone?(zone.label||`Strefa ${data.zones.findIndex(z=>z.zone_id===zone.zone_id)+1}`):(visit?.label||'Bez GPS');
    const meta=document.createElement('span');meta.className='visit-meta';
    meta.textContent=`${visit?.start_time||'czas nieznany'}–${visit?.end_time||'czas nieznany'} · ${label} · ${photos.length} zdjęć`;
    head.append(h,meta);
    if(!zone&&visit){
      if(visit.label_conflict&&visit.label_conflict.length){
        const conflict=document.createElement('div');conflict.className='zone-conflict';
        conflict.textContent='Konflikt etykiet po zmianie grupowania: '+visit.label_conflict.join(', ')+'. Wpisz etykietę, aby ustawić ją dla całego bloku.';
        section.appendChild(conflict);
      }
      const input=document.createElement('input');input.className='visit-label';input.maxLength=80;
      input.placeholder='Etykieta bloku bez GPS, np. Wadi Shab';input.value=visit.label||'';
      input.setAttribute('aria-label',`Etykieta bloku bez GPS: ${visit.day||'bez daty'}, ${visit.start_time||'bez godziny'}`);
      input.addEventListener('change',async()=>{
        try{
          setStatus('Zapisywanie etykiety bloku…','saving');
          const result=await api('/api/visit/'+encodeURIComponent(visit.visit_id),{label:input.value});
          data=result.data;setupControls();renderAll();setStatus('Etykieta bloku zapisana');
        }catch(e){setStatus(e.message,'error');}
      });
      head.appendChild(input);
    }
    section.appendChild(head);
    const grid=document.createElement('div');grid.className='grid';
    for(const photo of photos){if(rendered>=max)break;grid.appendChild(createCard(photo,visit));rendered++;}
    section.appendChild(grid);container.appendChild(section);
  }
  $('more').classList.toggle('hidden',visible.length<=rendered);$('empty').classList.toggle('hidden',visible.length>0);
}
function renderAll(){renderZones();renderTimeline();}
async function refresh(){const response=await fetch('/api/data',{cache:'no-store'});if(!response.ok)throw new Error('Nie udało się wczytać lokalnego indeksu');data=await response.json();setupControls();renderAll();setStatus('Gotowe — zmiany zapisują się lokalnie');}
let settingsTimer;
async function saveSettings(){clearTimeout(settingsTimer);settingsTimer=setTimeout(async()=>{try{setStatus('Zapisywanie ustawień…','saving');const response=await api('/api/settings',{zone_radius_m:Number($('zoneRadius').value),hotel_radius_m:Number($('hotelRadius').value),visit_gap_minutes:Number($('visitGap').value),proximity_zone_id:$('proximityZone').value});data=response.data;setupControls();renderAll();setStatus('Ustawienia zapisane');}catch(e){setStatus(e.message,'error');}},250);}
['dayFilter','zoneFilter','zoneMode','decisionFilter','search','proximityZone','hideNear'].forEach(id=>$(id).addEventListener(id==='search'?'input':'change',()=>{pageLimit=120;renderTimeline();if(id==='proximityZone')saveSettings();}));
['hotelRadius','zoneRadius','visitGap'].forEach(id=>$(id).addEventListener('input',()=>{updateRangeLabels();saveSettings();}));
$('more').addEventListener('click',()=>{pageLimit+=120;renderTimeline();});
refresh().catch(error=>{setStatus(error.message,'error');$('summary').textContent='Nie udało się wczytać lokalnej galerii.';});
</script></body></html>"""


def render_page(trip_id: str, token: str) -> bytes:
    # The page is self-contained: no remote scripts, fonts, maps, or image hosts.
    safe_trip = trip_id.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    page = _PAGE.replace("<title>Galeria podróży</title>", f"<title>Galeria — {safe_trip}</title>")
    page = page.replace("const TOKEN = __TOKEN__;", "const TOKEN = " + json.dumps(token) + ";")
    return page.encode("utf-8")


def make_handler(store: GalleryStore, token: str) -> type[BaseHTTPRequestHandler]:
    class GalleryHandler(BaseHTTPRequestHandler):
        server_version = "PhotoInventoryGallery/1"

        def log_message(self, format: str, *args: Any) -> None:
            # Avoid logging local URLs, filenames, notes, or other private data.
            return

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8")

        def _is_local_origin(self) -> bool:
            if self.client_address[0] not in {"127.0.0.1", "::1"}:
                return False
            origin = self.headers.get("Origin")
            if not origin:
                return True
            expected = {
                f"http://127.0.0.1:{self.server.server_port}",
                f"http://localhost:{self.server.server_port}",
            }
            return origin in expected

        def do_GET(self) -> None:  # noqa: N802 - stdlib handler API
            path = urlsplit(self.path).path
            if path == "/":
                self._send(200, render_page(store.trip_id, token), "text/html; charset=utf-8")
                return
            if path == "/api/data":
                try:
                    self._json(200, store.payload())
                except (OSError, ValueError) as exc:
                    self._json(500, {"error": str(exc)})
                return
            if path.startswith("/thumb/"):
                photo_id = unquote(path.removeprefix("/thumb/"))
                if not photo_id.startswith("ph-") or not photo_id[3:].isalnum() or len(photo_id) != 67:
                    self._send(404, b"Not found", "text/plain; charset=utf-8")
                    return
                try:
                    thumbnail = store.make_thumbnail(photo_id)
                    self._send(200, thumbnail.read_bytes(), "image/jpeg")
                except (OSError, KeyError, ValueError):
                    self._send(404, b"Preview unavailable", "text/plain; charset=utf-8")
                return
            self._send(404, b"Not found", "text/plain; charset=utf-8")

        def do_POST(self) -> None:  # noqa: N802 - stdlib handler API
            # Consume a bounded request body before rejecting an unauthenticated
            # POST. Otherwise Windows may reset the socket while unread body
            # bytes remain, hiding the intended 403 response from urllib.
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length < 0 or length > 16_384:
                    raise ValueError("Nieprawidłowy rozmiar żądania.")
                body = self.rfile.read(length) if length else b""
                if len(body) != length:
                    raise ValueError("Niekompletne żądanie.")
            except (TypeError, ValueError, OSError) as exc:
                self._json(400, {"error": str(exc)})
                return
            if not self._is_local_origin() or self.headers.get("X-Gallery-Token") != token:
                self._json(403, {"error": "Odmowa dostępu do lokalnego API galerii."})
                return
            try:
                if length <= 0:
                    raise ValueError("Nieprawidłowy rozmiar żądania.")
                payload = json.loads(body)
                if not isinstance(payload, dict):
                    raise ValueError("Dane muszą być obiektem JSON.")
                path = urlsplit(self.path).path
                if path.startswith("/api/photo/"):
                    photo_id = unquote(path.removeprefix("/api/photo/"))
                    unexpected = set(payload) - {"decision", "note"}
                    if unexpected or not payload:
                        raise ValueError("Żądanie może zawierać tylko decyzję i/lub notatkę.")
                    store.update_photo(photo_id, decision=payload.get("decision"), note=payload.get("note"))
                    self._json(200, {"ok": True})
                    return
                if path.startswith("/api/zone/"):
                    zone_id = unquote(path.removeprefix("/api/zone/"))
                    if set(payload) != {"label"}:
                        raise ValueError("Żądanie strefy wymaga samej etykiety.")
                    store.set_zone_label(zone_id, payload["label"])
                    self._json(200, {"ok": True, "data": store.payload()})
                    return
                if path.startswith("/api/visit/"):
                    visit_id = unquote(path.removeprefix("/api/visit/"))
                    if set(payload) != {"label"}:
                        raise ValueError("Żądanie bloku wymaga samej etykiety.")
                    store.set_visit_label(visit_id, payload["label"])
                    self._json(200, {"ok": True, "data": store.payload()})
                    return
                if path == "/api/settings":
                    allowed = {"zone_radius_m", "hotel_radius_m", "visit_gap_minutes", "proximity_zone_id"}
                    if set(payload) - allowed or not payload:
                        raise ValueError("Nieobsługiwane ustawienia galerii.")
                    store.update_settings(**payload)
                    self._json(200, {"ok": True, "data": store.payload()})
                    return
                self._json(404, {"error": "Nieznany endpoint."})
            except (json.JSONDecodeError, UnicodeDecodeError, TypeError, ValueError, KeyError, OSError) as exc:
                self._json(400, {"error": str(exc)})

    return GalleryHandler


def run_gallery_server(
    store: GalleryStore,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    open_browser: bool = True,
) -> None:
    if host not in {"127.0.0.1", "localhost"}:
        raise ValueError("Galeria może nasłuchiwać wyłącznie na tym komputerze (127.0.0.1).")
    token = secrets.token_urlsafe(32)
    server = ThreadingHTTPServer((host, port), make_handler(store, token))
    server.daemon_threads = True
    address, actual_port = server.server_address[:2]
    url = f"http://127.0.0.1:{actual_port}/"
    print(f"Lokalna galeria dla {store.trip_id}: {url}")
    print(f"Stan i miniatury są lokalne, w ignorowanym katalogu data/local_gallery. Zatrzymaj serwer: Ctrl+C.")
    if open_browser:
        threading.Timer(0.2, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        print("\nLokalna galeria zatrzymana.")
    finally:
        server.server_close()
