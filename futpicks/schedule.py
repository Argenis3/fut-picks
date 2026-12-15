"""Calendario de partidos desde fixturedownload.com (gratis, sin clave).

football-data.co.uk solo publica los próximos partidos cuando ya hay cuotas,
y lo hace en tandas (martes/miércoles para el fin de semana, viernes para
entre semana). Por eso a veces la app no mostraba nada para los próximos días.

fixturedownload.com tiene el calendario completo de la temporada con fecha y
hora UTC, y los resultados de los partidos ya jugados. Lo usamos para:
1. Listar los próximos partidos aunque aún no haya cuotas.
2. Saber qué partidos ya empezaron (y no mostrarlos como "próximos").
3. Obtener resultados de Champions, Europa League y Conference League, que
   el modelo de Champions necesita para comparar ligas entre sí.
"""

from __future__ import annotations

import json
from datetime import date

import pandas as pd
import requests

from .config import FIXTURES_BASE, LEAGUES
from .data import _download, current_season_start


def _season_year(code: str, today: date | None = None) -> int:
    lg = LEAGUES[code]
    today = today or date.today()
    return today.year if lg.calendar_year else current_season_start(today)


def load_feed(slug: str, year: int, max_age_hours: float = 6) -> pd.DataFrame:
    """Descarga un calendario completo. Columnas: date (UTC), home, away, hg, ag."""
    url = f"{FIXTURES_BASE}/{slug}-{year}"
    try:
        raw = _download(url, f"cal_{slug}_{year}.json", max_age_hours=max_age_hours)
        data = json.loads(raw.decode("utf-8"))
    except (requests.RequestException, ValueError):
        return pd.DataFrame(columns=["date", "home", "away", "hg", "ag"])
    df = pd.DataFrame(data)
    if df.empty:
        return pd.DataFrame(columns=["date", "home", "away", "hg", "ag"])
    return pd.DataFrame({
        "date": pd.to_datetime(df["DateUtc"], utc=True, errors="coerce").dt.tz_localize(None),
        "home": df["HomeTeam"].astype(str), "away": df["AwayTeam"].astype(str),
        "hg": pd.to_numeric(df["HomeTeamScore"], errors="coerce"),
        "ag": pd.to_numeric(df["AwayTeamScore"], errors="coerce"),
    }).dropna(subset=["date"])


def upcoming(code: str, now: pd.Timestamp, until: pd.Timestamp, today: date | None = None) -> pd.DataFrame:
    """Partidos sin jugar entre `now` y `until` (UTC) de una liga con calendario."""
    slug = LEAGUES[code].fixture_slug
    if not slug:
        return pd.DataFrame(columns=["league", "date", "home", "away"])
    df = load_feed(slug, _season_year(code, today), max_age_hours=3)
    df = df[df["hg"].isna() & (df["date"] >= now) & (df["date"] <= until)]
    return df.assign(league=code)[["league", "date", "home", "away"]].reset_index(drop=True)


def cup_results(years: list[int]) -> pd.DataFrame:
    """Resultados de Champions, Europa y Conference League de esas temporadas."""
    from .config import EURO_CUPS

    frames = []
    current = current_season_start()
    for slug in EURO_CUPS:
        for y in years:
            # Temporadas cerradas no cambian: caché de un año
            df = load_feed(slug, y, max_age_hours=6 if y == current else 24 * 365)
            frames.append(df.assign(cup=slug))
    df = pd.concat(frames, ignore_index=True)
    return df.dropna(subset=["hg", "ag"]).reset_index(drop=True)
