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
}


def get_key() -> str | None:
    _load_dotenv()
    return os.environ.get("ODDS_API_KEY") or None


def credits_left() -> int | None:
    path = CACHE_DIR / "odds_api_credits.json"
    if path.exists():
        return json.loads(path.read_text()).get("remaining")
    return None


def fetch_events(code: str, max_age_hours: float = 12) -> list[dict]:
    """Eventos con cuotas de una liga (con caché en disco)."""
    key = get_key()
    sport = SPORT_KEYS.get(code)
    if not key or not sport:
        return []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"odds_{code}.json"
    if path.exists() and time.time() - path.stat().st_mtime < max_age_hours * 3600:
        return json.loads(path.read_text(encoding="utf-8"))
    r = requests.get(f"{BASE}/{sport}/odds", timeout=30, params={
        "apiKey": key, "regions": "eu", "markets": "h2h,totals", "oddsFormat": "decimal",
    })
    if r.status_code == 401:
        raise RuntimeError("The Odds API: la clave no es válida")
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
