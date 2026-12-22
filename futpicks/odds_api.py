"""Cuotas desde The Odds API (the-odds-api.com).

Plan gratis: 500 créditos al mes. Cada consulta cuesta (mercados x regiones):
pedimos 2 mercados (1X2 y totales) en 1 región (casas europeas) = 2 créditos
por liga. Para no gastarlos:
- Solo se consulta en ligas donde football-data NO tiene cuotas para los
  próximos partidos (Champions, Liga MX, MLS, Arabia, o cuando football-data
  aún no publicó la tanda).
- Cada respuesta se guarda 12 horas en data/api/.

La clave va en el archivo .env como ODDS_API_KEY=...
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import requests

from .api_football import _load_dotenv
from .config import DATA_DIR

BASE = "https://api.the-odds-api.com/v4/sports"
CACHE_DIR = DATA_DIR / "api"

SPORT_KEYS = {
    "E0": "soccer_epl", "E1": "soccer_efl_champ", "SP1": "soccer_spain_la_liga",
    "I1": "soccer_italy_serie_a", "D1": "soccer_germany_bundesliga", "F1": "soccer_france_ligue_one",
    "N1": "soccer_netherlands_eredivisie", "T1": "soccer_turkey_super_league", "SC0": "soccer_spl",
    "P1": "soccer_portugal_primeira_liga", "B1": "soccer_belgium_first_div",
    "G1": "soccer_greece_super_league", "MEX": "soccer_mexico_ligamx", "USA": "soccer_usa_mls",
    "CL": "soccer_uefa_champs_league", "EL": "soccer_uefa_europa_league",
    "ECL": "soccer_uefa_europa_conference_league", "POL": "soccer_poland_ekstraklasa", "SAU": "soccer_saudi_arabia_pro_league",
    "AUT": "soccer_austria_bundesliga", "SUI": "soccer_switzerland_superleague",
    "DEN": "soccer_denmark_superliga", "NOR": "soccer_norway_eliteserien", "SWE": "soccer_sweden_allsvenskan",
    "E2": "soccer_england_league1", "E3": "soccer_england_league2", "SP2": "soccer_spain_segunda_division",
    "I2": "soccer_italy_serie_b", "D2": "soccer_germany_bundesliga2", "F2": "soccer_france_ligue_two",
    # Copas nacionales
    "EFLC": "soccer_england_efl_cup", "FAC": "soccer_fa_cup", "CDR": "soccer_spain_copa_del_rey",
    "DFB": "soccer_germany_dfb_pokal", "CDF": "soccer_france_coupe_de_france",
}
# Para las que no sabemos la llave exacta, se busca por título en /v4/sports
# (la lista de deportes es gratis: no gasta créditos).
SPORT_TITLES = {
    "CIT": ["coppa italia"], "KNVB": ["knvb", "dutch cup", "netherlands cup"],
    "TDP": ["taca de portugal", "portugal cup"], "EFLC": ["efl cup", "carabao"],
    "FAC": ["fa cup"], "CDR": ["copa del rey"], "DFB": ["dfb pokal", "dfb-pokal"],
    "CDF": ["coupe de france"],
}


def get_key() -> str | None:
    _load_dotenv()
    return os.environ.get("ODDS_API_KEY") or None


def credits_left() -> int | None:
    path = CACHE_DIR / "odds_api_credits.json"
    if path.exists():
        return json.loads(path.read_text()).get("remaining")
    return None


def active_sports(max_age_hours: float = 24) -> list[dict] | None:
    """Deportes con mercados abiertos ahora (no gasta créditos). None si no se pudo consultar."""
    key = get_key()
    if not key:
        return None
    path = CACHE_DIR / "sports.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_hours * 3600:
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        r = requests.get(BASE, params={"apiKey": key}, timeout=20)
        r.raise_for_status()
        data = r.json()
    except (requests.RequestException, ValueError):
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def has_sport(code: str) -> bool:
    return code in SPORT_KEYS or code in SPORT_TITLES


def sport_key(code: str, sports: list[dict] | None = None) -> str | None:
    """Llave de The Odds API para una competición, o None si ahora no tiene mercados abiertos.

    Si no hay lista de deportes (sin conexión), se usa la llave fija de SPORT_KEYS.
    """
    if sports is None:
        return SPORT_KEYS.get(code)
    active = {s["key"] for s in sports if s.get("active", True)}
    if SPORT_KEYS.get(code) in active:
        return SPORT_KEYS[code]
    from .names import normalize
    for s in sports:
        if s["key"] in active and s.get("group", "Soccer") == "Soccer":
            title = normalize(f"{s.get('title', '')} {s.get('description', '')}")
            if any(normalize(t) in title for t in SPORT_TITLES.get(code, [])):
                return s["key"]
    return None


def fetch_events(code: str, max_age_hours: float = 12) -> list[dict]:
    """Eventos con cuotas de una liga (con caché en disco)."""
    key = get_key()
    if not key or not has_sport(code):
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"odds_{code}.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_hours * 3600:
        return json.loads(path.read_text(encoding="utf-8"))
    sport = sport_key(code, active_sports())
    if not sport:
        return []  # sin mercados abiertos (copa en pausa o eliminada): no se gasta un crédito
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"odds_{code}.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_hours * 3600:
        return json.loads(path.read_text(encoding="utf-8"))
    r = requests.get(f"{BASE}/{sport}/odds", timeout=30, params={
        "apiKey": key, "regions": "eu", "markets": "h2h,totals", "oddsFormat": "decimal",
    })
    if r.status_code == 401:
        raise RuntimeError("The Odds API: la clave no es válida")
    if r.status_code == 404:
        return []  # llave desconocida o competición sin mercados
    r.raise_for_status()
    rem = r.headers.get("x-requests-remaining")
    if rem is not None:
        (CACHE_DIR / "odds_api_credits.json").write_text(json.dumps({"remaining": int(float(rem))}))
    data = r.json()
    path.write_text(json.dumps(data), encoding="utf-8")
    return data


def events_to_frame(events: list[dict], code: str) -> pd.DataFrame:
    """Promedia las cuotas de todas las casas (igual que la columna 'Avg' de football-data)."""
    rows = []
    for ev in events:
        home, away = ev["home_team"], ev["away_team"]
        acc: dict[str, list[float]] = {k: [] for k in ("odds_h", "odds_d", "odds_a", "odds_over25", "odds_under25")}
        for bm in ev.get("bookmakers", []):
            for mk in bm.get("markets", []):
                for o in mk.get("outcomes", []):
                    if mk["key"] == "h2h":
                        col = {home: "odds_h", away: "odds_a", "Draw": "odds_d"}.get(o["name"])
                    elif mk["key"] == "totals" and float(o.get("point", 0)) == 2.5:
                        col = {"Over": "odds_over25", "Under": "odds_under25"}.get(o["name"])
                    else:
                        col = None
                    if col:
                        acc[col].append(float(o["price"]))
        rows.append({
            "league": code,
            "date": pd.Timestamp(ev["commence_time"]).tz_convert("UTC").tz_localize(None),
            "home": home, "away": away,
            **{k: (float(np.mean(v)) if v else np.nan) for k, v in acc.items()},
            "n_books": len(ev.get("bookmakers", [])),
        })
    return pd.DataFrame(rows)
