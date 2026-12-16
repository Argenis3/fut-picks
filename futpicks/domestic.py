"""Copas nacionales: EFL Cup, FA Cup, Copa del Rey, Coppa Italia, DFB-Pokal...

Tienen dos problemas que las ligas no tienen:

1. No hay calendario gratis en fixturedownload ni en football-data. Lo sacamos
   de la API pública de ESPN (la misma que ya usamos para los props de
   jugadores): scoreboard?dates=AAAAMM trae todos los partidos de un mes, los
   jugados con marcador y los que faltan con fecha y hora.

2. Se cruzan equipos de divisiones distintas (el Arsenal contra un equipo de
   League Two, el Real Madrid contra uno de Segunda RFEF). Un Dixon-Coles por
   liga no sabe comparar a un equipo de Premier con uno de League Two.

La solución es la misma idea que el modelo europeo (europe.py), pero dentro de
un país: UN modelo con todas las divisiones que tenemos de ese país (Inglaterra:
Premier, Championship, League One, League Two y National League) más los
partidos de sus copas. Cada división tiene un nivel propio que el modelo
aprende de dos cosas: los equipos que suben y bajan (el mismo equipo jugó en
dos divisiones) y los cruces de copa.

Los equipos que no juegan en ninguna división con datos (amateurs de la FA
Cup, Segunda/Tercera RFEF en la Copa del Rey, regionales de la Coupe de
France) caen en una liga "OTRA". Su nivel se aprende solo de sus partidos de
copa, y como red de seguridad nunca puede quedar por encima de la división
más débil que sí tenemos (ver `apply_fallback`). Un equipo que nunca hemos
visto se predice como el promedio de "OTRA".

Prórroga: ESPN da el marcador final, con la prórroga incluida. El modelo y
las apuestas 1X2 son a 90 minutos, así que cuando un partido fue a prórroga
o penales se guarda como empate con el marcador del equipo que menos goles
metió (1-1 que acabó 2-1 en la prórroga se guarda 1-1). Acierta siempre que
en la prórroga solo marque un equipo, que es lo normal.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import requests

from .config import COUNTRY_LEAGUES, LEAGUES, RAW_DIR
from .europe import build_dataset
from .model import DixonColes

BASE = "https://site.web.api.espn.com/apis/site/v2/sports/soccer"
HEADERS = {"User-Agent": "Mozilla/5.0 (fut-picks; uso personal)", "Accept": "application/json"}
COLS = ["date", "home", "away", "hg", "ag", "completed", "neutral"]

# Parámetros del modelo por país. ridge=6 está entre el de una liga (3) y el
# europeo (12): hay más equipos y algunos (los de "OTRA") con pocos partidos.
MODEL_KW = {"ridge": 6.0, "league_ridge": 3.0}
# Margen mínimo por debajo de la división más débil para la liga "OTRA"
OTHER_GAP = 0.15


# --------------------------------------------------------------------------- #
# Descarga (ESPN) con caché
# --------------------------------------------------------------------------- #
def _went_to_extra_time(ev: dict) -> bool:
    st = (ev.get("status") or {}).get("type") or {}
    txt = " ".join(str(st.get(k, "")) for k in ("name", "description", "detail", "shortDetail")).upper()
    # STATUS_FINAL_AET, STATUS_FINAL_PEN, "AET", "FT-Pens", "Penalties", "Extra Time"
    return re.search(r"AET\b|_PEN\b|PENS\b|PENALT|EXTRA.?TIME", txt) is not None


def parse_scoreboard(data: dict) -> list[dict]:
    """Partidos de un scoreboard de ESPN. Marcador a 90' (ver nota de la prórroga arriba)."""
    rows = []
    for ev in data.get("events", []):
        try:
            comp = ev["competitions"][0]
            side = {c["homeAway"]: c for c in comp["competitors"]}
            home, away = side["home"]["team"]["displayName"], side["away"]["team"]["displayName"]
        except (KeyError, IndexError, TypeError):
            continue
        st = (ev.get("status") or {}).get("type") or {}
        done = bool(st.get("completed"))
        hg = ag = None
        if done:
            try:
                hg, ag = int(float(side["home"].get("score"))), int(float(side["away"].get("score")))
            except (TypeError, ValueError):
                done = False
            else:
                if _went_to_extra_time(ev):
                    hg = ag = min(hg, ag)
        if not done and st.get("state") != "pre":
            continue  # en juego, aplazado o cancelado: ni resultado ni "próximo"
        rows.append({"date": ev.get("date"), "home": home, "away": away, "hg": hg, "ag": ag,
                     "completed": done, "neutral": bool(comp.get("neutralSite"))})
    return rows


def month_matches(slug: str, yyyymm: str, today: date | None = None) -> list[dict]:
    """Partidos de una copa en un mes. Meses cerrados se guardan para siempre."""
    today = today or date.today()
    closed = pd.Period(yyyymm, "M").end_time.date() < today - pd.Timedelta(days=7)
    # Los meses abiertos se llaman cal_*.json para que el botón "Actualizar" los borre
    name = f"espncup_{slug}_{yyyymm}.json" if closed else f"cal_espn_{slug}_{yyyymm}.json"
    path = RAW_DIR / name
    max_age = 24 * 365 if closed else 3
    if path.exists() and time.time() - path.stat().st_mtime < max_age * 3600:
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        r = requests.get(f"{BASE}/{slug}/scoreboard", params={"dates": yyyymm, "limit": 500},
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        rows = parse_scoreboard(r.json())
    except (requests.RequestException, ValueError):
        if path.exists():  # sin internet: mejor datos viejos que nada
            return json.loads(path.read_text(encoding="utf-8"))
        return []
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


def _frame(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"], utc=True, errors="coerce").dt.tz_localize(None)
    df["hg"] = pd.to_numeric(df["hg"], errors="coerce")
    df["ag"] = pd.to_numeric(df["ag"], errors="coerce")
    return df.dropna(subset=["date"]).drop_duplicates(["date", "home", "away"]).sort_values("date").reset_index(drop=True)


def load_months(slug: str, months: list[str], today: date | None = None) -> pd.DataFrame:
    with ThreadPoolExecutor(max_workers=6) as ex:
        chunks = list(ex.map(lambda m: month_matches(slug, m, today), months))
    return _frame([r for ch in chunks for r in ch])


def season_months(year: int, today: date | None = None) -> list[str]:
    """Meses de la temporada que empieza en julio de `year`, sin pasar del mes actual."""
    today = today or date.today()
    last = pd.Period(today, "M")
    return [str(p).replace("-", "") for p in pd.period_range(f"{year}-07", f"{year + 1}-06", freq="M") if p <= last]


def cup_results(code: str, years: list[int], today: date | None = None) -> pd.DataFrame:
    """Resultados (a 90') de una copa en esas temporadas. Columnas: date, home, away, hg, ag, cup."""
    slug = LEAGUES[code].espn_slug
    months = [m for y in years for m in season_months(y, today)]
    df = load_months(slug, months, today)
    df = df[df["completed"].astype(bool)].dropna(subset=["hg", "ag"])
    return df.assign(cup=code)[["date", "home", "away", "hg", "ag", "cup"]].reset_index(drop=True)


def country_cups(country: str) -> list[str]:
    return [c for c, lg in LEAGUES.items() if lg.source == "dcup" and lg.country == country]


def country_cup_results(country: str, years: list[int], today: date | None = None) -> pd.DataFrame:
    frames = [cup_results(c, years, today) for c in country_cups(country)]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["date", "home", "away", "hg", "ag", "cup"])
    return pd.concat(frames, ignore_index=True)


def upcoming(code: str, now: pd.Timestamp, until: pd.Timestamp, today: date | None = None) -> pd.DataFrame:
    """Partidos sin jugar de una copa entre `now` y `until` (UTC). Columnas: league, date, home, away."""
    slug = LEAGUES[code].espn_slug
    months = sorted({str(p).replace("-", "") for p in pd.period_range(now, until, freq="M")})
    df = load_months(slug, months, today)
    df = df[~df["completed"].astype(bool) & (df["date"] >= now) & (df["date"] <= until)]
    # Rondas sin rival definido todavía ("Winner of ...", "TBD"): no se pueden predecir
    bad = df["home"].str.contains("Winner|TBD|/", case=False) | df["away"].str.contains("Winner|TBD|/", case=False)
    df = df[~bad]
    return df.assign(league=code)[["league", "date", "home", "away"]].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Modelo por país
# --------------------------------------------------------------------------- #
def apply_fallback(model: DixonColes, gap: float = OTHER_GAP) -> DixonColes:
    """Que "OTRA" (equipos sin liga con datos) nunca quede por encima de la división más débil.

    Con pocos partidos de copa el nivel de "OTRA" se queda cerca de 0 (el
    centro del prior), que en un país equivale a una división intermedia: un
    amateur se predeciría como uno de League One. Aquí se corrige: si "OTRA"
    no tiene partidos, o su fuerza supera a la de la división más floja menos
    `gap`, se baja a ese tope. A los equipos de "OTRA" que el modelo ya conoce
    se les aplica el mismo desplazamiento, para que la tabla sea coherente.
    """
    lg_att, lg_def = model.league_attack, model.league_defence
    known = [k for k in lg_att if k != model.unknown_league]
    if not known:
        return model
    weakest = min(known, key=lambda k: lg_att[k] - lg_def[k])
    cap_att, cap_def = lg_att[weakest] - gap / 2, lg_def[weakest] + gap / 2
    cur_att = lg_att.get(model.unknown_league)
    cur_def = lg_def.get(model.unknown_league)
    if cur_att is None or (cur_att - cur_def) > (cap_att - cap_def):
        d_att = cap_att - (cur_att if cur_att is not None else 0.0)
        d_def = cap_def - (cur_def if cur_def is not None else 0.0)
        lg_att[model.unknown_league], lg_def[model.unknown_league] = cap_att, cap_def
        if cur_att is not None:
            other = [i for i, t in enumerate(model.teams) if model.team_league.get(t, model.unknown_league) == model.unknown_league]
            model.attack[other] += d_att
            model.defence[other] += d_def
    return model


def fit_domestic(histories: dict[str, pd.DataFrame], cups: pd.DataFrame,
                 as_of: pd.Timestamp | None = None, **model_kw) -> tuple[DixonColes, dict[str, str]]:
    """Modelo de un país: sus divisiones + sus copas. Devuelve (modelo, traducción de nombres ESPN)."""
    matches, tl, mapping = build_dataset(histories, cups)
    kw = {**MODEL_KW, **model_kw}
    model = DixonColes(**kw).fit(matches, as_of=as_of, team_league=tl)
    return apply_fallback(model), mapping


def country_codes(country: str) -> list[str]:
    return COUNTRY_LEAGUES.get(country, [])
