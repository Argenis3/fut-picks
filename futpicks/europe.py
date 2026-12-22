"""Modelo conjunto europeo, para predecir la Champions League.

El problema: en Champions se enfrentan equipos que nunca juegan entre sí en
liga. Un Dixon-Coles por liga sabe que el Celtic es el mejor de Escocia, pero
no sabe cuánto vale eso frente al Arsenal.

La solución: ajustar UN modelo con todas las ligas europeas a la vez, más los
partidos de Champions, Europa League y Conference League de las últimas
temporadas. Cada equipo tiene su fuerza dentro de su liga y cada liga tiene un
nivel propio (ver `team_league` en model.py). Los partidos de copas son los que
"conectan" las ligas y permiten estimar esos niveles.

Los nombres de equipos de fixturedownload (copas) se traducen a los de
football-data (ligas) con names.match_team en modo estricto. Los que no
coinciden (equipos de ligas que no tenemos, como Slavia Praga) quedan con su
nombre y van a la liga "OTRA".
"""

from __future__ import annotations

import pandas as pd

from .config import LEAGUES
from .model import DixonColes
from .names import match_team


def europe_codes() -> list[str]:
    return [c for c, lg in LEAGUES.items() if lg.europe]


def team_league_map(histories: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Liga de cada equipo según su partido de liga más reciente (por ascensos/descensos)."""
    rows = []
    for code, df in histories.items():
        if df.empty:
            continue
        for side in ("home", "away"):
            rows.append(df[[side, "date"]].rename(columns={side: "team"}).assign(league=code))
    if not rows:
        return {}
    allr = pd.concat(rows).sort_values("date")
    return allr.groupby("team")["league"].last().to_dict()


def map_cup_names(names: list[str], team_league: dict[str, str]) -> dict[str, str]:
    cands = list(team_league)
    out = {}
    for n in sorted(set(names)):
        m = match_team(n, cands, strict=True)
        out[n] = m if m is not None else n
    return out


def build_dataset(histories: dict[str, pd.DataFrame], cups: pd.DataFrame):
    """Une ligas + copas. Devuelve (partidos, liga_de_cada_equipo, traducción_de_nombres)."""
    tl = team_league_map(histories)
    dom = [df[["date", "home", "away", "hg", "ag"]].assign(comp=code) for code, df in histories.items() if not df.empty]
    mapping = map_cup_names(list(cups["home"]) + list(cups["away"]), tl) if not cups.empty else {}
    if not cups.empty:
        c = cups.assign(home=cups["home"].map(mapping), away=cups["away"].map(mapping), comp=cups["cup"])
        dom.append(c[["date", "home", "away", "hg", "ag", "comp"]])
    matches = pd.concat(dom, ignore_index=True).dropna(subset=["hg", "ag"]).sort_values("date")
    return matches.reset_index(drop=True), tl, mapping


def fit_europe(histories: dict[str, pd.DataFrame], cups: pd.DataFrame,
               as_of: pd.Timestamp | None = None, **model_kw) -> tuple[DixonColes, dict[str, str]]:
    matches, tl, mapping = build_dataset(histories, cups)
    model = DixonColes(**model_kw).fit(matches, as_of=as_of, team_league=tl)
    return model, mapping


def league_strength(model: DixonColes, other_label: str = "Otras ligas (sin datos)") -> pd.DataFrame:
    """Nivel de cada liga: goles que marcaría/recibiría su equipo promedio contra el promedio europeo."""
    import numpy as np
    rows = []
    for lg, a in model.league_attack.items():
        d = model.league_defence[lg]
        name = LEAGUES[lg].name if lg in LEAGUES else other_label
        rows.append({"liga": name, "ataque": a, "defensa": d, "fuerza": a - d,
                     "goles_a_favor_esp": float(np.exp(model.base + a)),
                     "goles_en_contra_esp": float(np.exp(model.base + d))})
    return pd.DataFrame(rows).sort_values("fuerza", ascending=False).reset_index(drop=True)
