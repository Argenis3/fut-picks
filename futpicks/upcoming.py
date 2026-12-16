"""Arma la lista de próximos partidos combinando dos fuentes.

- Calendario (fixturedownload): todos los partidos con hora, aunque no haya cuotas.
- football-data fixtures: los partidos que ya tienen cuotas publicadas.

Se parte del calendario, se traducen los nombres a los de football-data, y a
cada partido se le pegan las cuotas si football-data ya las publicó. Las ligas
sin calendario (Bélgica, Grecia, Liga MX...) solo aparecen cuando
football-data publica sus cuotas. Las copas nacionales sacan su calendario de
ESPN (futpicks/domestic.py).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from .config import LEAGUES
from .data import NORMALIZED_COLUMNS
from .europe import map_cup_names
from .names import match_team, normalize
import difflib
from . import domestic, schedule


def _in_window(df: pd.DataFrame, now: pd.Timestamp, until: pd.Timestamp) -> pd.DataFrame:
    d = df["date"]
    no_time = (d == d.dt.normalize())  # sin hora: se queda si es de hoy en adelante
    keep = ((d >= now) | (no_time & (d >= now.normalize()))) & (d <= until)
    return df[keep]


def assemble(
    codes: list[str],
    now: pd.Timestamp,
    until: pd.Timestamp,
    fd_fixtures: pd.DataFrame,
    team_lists: dict[str, list[str]],
    europe_team_league: dict[str, str] | None = None,
    cal_loader: Callable = schedule.upcoming,
    domestic_tl: dict[str, dict[str, str]] | None = None,
    dcal_loader: Callable = domestic.upcoming,
) -> pd.DataFrame:
    """`domestic_tl`: para cada copa nacional, la liga de cada equipo de su modelo
    (sirve para traducir los nombres de ESPN a los de football-data)."""
    odds_cols = [c for c in NORMALIZED_COLUMNS if c.startswith(("odds_", "close_"))]
    frames = []
    for code in codes:
        lg = LEAGUES[code]
        if lg.source == "dcup":
            cal = dcal_loader(code, now, until)
        else:
            cal = cal_loader(code, now, until) if lg.fixture_slug else pd.DataFrame()
        fdx = fd_fixtures[fd_fixtures["league"] == code] if not fd_fixtures.empty else pd.DataFrame()
        if not fdx.empty:
            fdx = _in_window(fdx, now, until)

        if cal.empty:
            if not fdx.empty:
                frames.append(fdx.assign(has_odds=True))
            continue

        # Traducir nombres del calendario a los de football-data
        names = sorted(set(cal["home"]) | set(cal["away"]))
        mapping = _name_map(code, names, team_lists, europe_team_league, domestic_tl)
        cal = cal.assign(home=cal["home"].map(mapping), away=cal["away"].map(mapping))

        out = pd.DataFrame({c: np.nan for c in NORMALIZED_COLUMNS}, index=cal.index)
        out[["league", "date", "home", "away"]] = cal[["league", "date", "home", "away"]]
        out["season"] = None
        out["has_odds"] = False
        if not fdx.empty:
            key = fdx.set_index(["home", "away"])
            key = key[~key.index.duplicated()]
            for i, r in out.iterrows():
                k = (r["home"], r["away"])
                if k in key.index:
                    out.loc[i, odds_cols] = key.loc[k, odds_cols].to_numpy(dtype=float)
                    out.loc[i, "has_odds"] = True
            # Partidos con cuotas que el calendario no tenía (cambios de fecha, etc.)
            seen = set(zip(out["home"], out["away"]))
            extra = fdx[[(h, a) not in seen for h, a in zip(fdx["home"], fdx["away"])]]
            if not extra.empty:
                frames.append(extra.assign(has_odds=True))
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS + ["has_odds"])
    res = pd.concat(frames, ignore_index=True)
    return res.sort_values("date").reset_index(drop=True)


def _name_map(code, names, team_lists, europe_team_league=None, domestic_tl=None) -> dict[str, str]:
    src = LEAGUES[code].source
    if src == "cups":
        return map_cup_names(names, europe_team_league or {})
    if src == "dcup":
        return map_cup_names(names, (domestic_tl or {}).get(code, {}))
    cands = team_lists.get(code, [])
    return {n: (match_team(n, cands) or n) for n in names}


def attach_external_odds(
    fx: pd.DataFrame,
    ext: pd.DataFrame,
    code: str,
    now: pd.Timestamp,
    until: pd.Timestamp,
    team_lists: dict[str, list[str]],
    europe_team_league: dict[str, str] | None = None,
    domestic_tl: dict[str, dict[str, str]] | None = None,
) -> pd.DataFrame:
    """Pega cuotas de otra fuente (The Odds API) a los partidos sin cuotas de una liga.

    Los partidos que la otra fuente tiene y nosotros no (p. ej. Liga MX, que no
    tiene calendario gratis) se agregan como nuevos.
    """
    if ext.empty:
        return fx
    ext = _in_window(ext, now, until)
    if ext.empty:
        return fx
    names = sorted(set(ext["home"]) | set(ext["away"]))
    mapping = _name_map(code, names, team_lists, europe_team_league, domestic_tl)
    ext = ext.assign(home=ext["home"].map(mapping), away=ext["away"].map(mapping))
    odds = ["odds_h", "odds_d", "odds_a", "odds_over25", "odds_under25"]

    fx = fx.copy()
    ext = ext.reset_index(drop=True)
    used: set[int] = set()
    for i in fx.index[(fx["league"] == code) & ~fx["has_odds"].astype(bool)]:
        h, a, d = fx.at[i, "home"], fx.at[i, "away"], fx.at[i, "date"]
        # Mismo partido = mismo local y visitante; si un nombre no se pudo traducir
        # (equipos de ligas sin datos), basta con uno igual y hora de inicio cercana.
        same = ext.index[(ext["home"] == h) & (ext["away"] == a)]
        if len(same) == 0:
            close = (ext["date"] - d).abs() <= pd.Timedelta(hours=3)
            same = ext.index[close & ((ext["home"] == h) | (ext["away"] == a))]
        if len(same) == 0:
            # Último recurso: ningún nombre coincide (dos equipos de ligas sin datos, p. ej.
            # "S. Bratislava" vs "ŠK Slovan Bratislava"): el más parecido de los que empiezan a la misma hora
            cand = ext.index[close]
            target = normalize(f"{h} {a}")
            scored = sorted(((difflib.SequenceMatcher(None, target, normalize(f"{ext.at[j, 'home']} {ext.at[j, 'away']}")).ratio(), j)
                             for j in cand), reverse=True)
            if scored and scored[0][0] >= 0.5:
                same = [scored[0][1]]
        same = [j for j in same if j not in used]
        if same:
            j = same[0]
            fx.loc[i, odds] = ext.loc[j, odds].to_numpy(dtype=float)
            fx.at[i, "has_odds"] = True
            used.add(j)
    have = set(zip(fx.loc[fx["league"] == code, "home"], fx.loc[fx["league"] == code, "away"]))
    new = ext[[(j not in used) and ((h, a) not in have) for j, h, a in zip(ext.index, ext["home"], ext["away"])]]
    if not new.empty:
        add = pd.DataFrame({c: np.nan for c in NORMALIZED_COLUMNS}, index=range(len(new)))
        for c in ["league", "date", "home", "away", *odds]:
            add[c] = new[c].to_numpy()
        add["season"] = None
        add["has_odds"] = True
        fx = pd.concat([fx, add], ignore_index=True)
    return fx.sort_values("date").reset_index(drop=True)
