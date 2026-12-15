"""Props de jugadores (por ahora solo Premier League).

Fuente: la API pública del Fantasy oficial de la Premier League
(fantasy.premierleague.com/api/bootstrap-static/). Es gratis, no pide clave y
trae por jugador: minutos, titularidades, goles, asistencias, xG, xA,
amarillas, estado (lesionado/suspendido) y probabilidad de jugar la próxima
jornada. Para otras ligas no encontramos una fuente gratis que funcione hoy
(Understat está caído y FBref bloquea descargas automáticas).

Método para "anota en cualquier momento":

1. Cuota del jugador en los goles de su equipo: su xG (mezclado 75/25 con sus
   goles reales, porque definir bien es en parte habilidad) dividido entre el
   total del equipo. Si Haaland tiene 30% del xG del City, se espera que meta
   ~30% de los goles del City.
2. Goles esperados del jugador en ESTE partido = goles esperados del equipo
   (del modelo Dixon-Coles, ya ajustado por el rival) x su cuota x probabilidad
   de que juegue.
3. Como los goles siguen ~Poisson: P(anota) = 1 - exp(-goles esperados).

Las asistencias igual con xA. Las tarjetas usan su tasa por 90 minutos
(encogida hacia el promedio) y sus minutos medios por partido.

Remates y remates a puerta (estimados). El Fantasy NO publica remates por
jugador, así que se estiman: remates esperados del equipo en este partido (del
modelo de remates de football-data, ajustado por rival) x la cuota del jugador
en el "threat" del equipo. El "threat" del Fantasy es un índice que Opta arma
con los remates y toques en zona de peligro, así que sigue bastante bien a la
cuota de remates (80% threat + 20% xG). Ejemplo, dic-2026: Haaland tiene 24%
del threat del City; con ~16 remates esperados del City salen ~4 suyos, que es
su media real. Es una estimación, no un dato: trátalo con más cautela que goles.

Tacleadas: el Fantasy sí las publica desde 2025-26 (junto con despejes,
bloqueos e intercepciones, y recuperaciones). Se usa su tasa por 90 encogida
hacia la media de su posición, por sus minutos esperados. No se ajusta por
rival (contra un equipo que tiene mucho la pelota se taclea más): limitación.

Limitación honesta: usamos la cuota del jugador sobre TODA la temporada. Si
cambió de rol (nuevo titular, vuelve de lesión), el número va a estar desfasado.
Revisa alineaciones antes de apostar: es lo que más mueve estos mercados.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from .data import _download
from .names import match_team

FPL_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
POSITIONS = {1: "POR", 2: "DEF", 3: "MED", 4: "DEL"}
UNAVAILABLE = {"i", "s", "u", "n"}  # lesionado, suspendido, no disponible, cedido


def load_fpl_raw() -> dict:
    return json.loads(_download(FPL_URL, "fpl_bootstrap.json", max_age_hours=6).decode("utf-8"))


def players_table(raw: dict, fd_teams: list[str]) -> pd.DataFrame:
    """Tabla de jugadores con el nombre de equipo traducido al de football-data."""
    teams = {t["id"]: t["name"] for t in raw["teams"]}
    team_map = {tid: (match_team(name, fd_teams) or name) for tid, name in teams.items()}
    games = max(1, sum(1 for e in raw.get("events", []) if e.get("finished")))
    df = pd.DataFrame(raw["elements"])
    df = df[df["minutes"] > 0].copy()
    num = ["minutes", "starts", "goals_scored", "assists", "expected_goals", "expected_assists", "yellow_cards",
           "threat", "tackles", "recoveries", "clearances_blocks_interceptions"]
    for c in num:
        if c not in df:
            df[c] = 0  # temporadas viejas del Fantasy no traen estadísticas defensivas
    df[num] = df[num].apply(pd.to_numeric, errors="coerce").fillna(0)
    out = pd.DataFrame({
        "jugador": df["web_name"], "equipo": df["team"].map(team_map),
        "pos": df["element_type"].map(POSITIONS), "status": df["status"],
        "chance": pd.to_numeric(df["chance_of_playing_next_round"], errors="coerce"),
        "minutos": df["minutes"], "titular": df["starts"], "goles": df["goals_scored"],
        "asist": df["assists"], "xg": df["expected_goals"], "xa": df["expected_assists"],
        "amarillas": df["yellow_cards"], "threat": df["threat"],
        "tacleadas": df["tackles"], "recuperaciones": df["recoveries"],
        "cbi": df["clearances_blocks_interceptions"],
        "penales": pd.to_numeric(df.get("penalties_order"), errors="coerce") == 1,
    })
    out["min_por_partido"] = (out["minutos"] / games).clip(upper=90)
    return out.reset_index(drop=True)


def _poisson_at_least(mean, k: int):
    """P(X >= k) con X ~ Poisson(mean)."""
    mean = np.asarray(mean, dtype=float)
    cdf = sum(np.exp(-mean) * mean ** i / math.factorial(i) for i in range(k))
    return 1 - cdf


def player_props(players: pd.DataFrame, team: str, team_goals: float, top: int = 15,
                 team_shots: float | None = None, team_sot: float | None = None,
                 sort_by: str = "Anota") -> pd.DataFrame:
    """Probabilidades de props para los jugadores de `team`.

    team_goals: goles esperados del equipo en el partido (Dixon-Coles).
    team_shots / team_sot: remates y remates a puerta esperados del equipo
    (modelo de conteos). Si faltan, no se calculan los props de remates.
    """
    p = players[players["equipo"] == team].copy()
    if p.empty:
        return p
    p["disp"] = np.where(p["status"].isin(UNAVAILABLE), 0.0, p["chance"].fillna(100) / 100)

    g_mix = 0.75 * p["xg"] + 0.25 * p["goles"]
    a_mix = 0.75 * p["xa"] + 0.25 * p["asist"]
    team_total = max(g_mix.sum(), 1e-6)
    p["goles_esp"] = team_goals * g_mix / team_total * p["disp"]
    p["asist_esp"] = team_goals * a_mix / team_total * p["disp"]

    p["Anota"] = 1 - np.exp(-p["goles_esp"])
    p["Anota 2+"] = 1 - np.exp(-p["goles_esp"]) * (1 + p["goles_esp"])
    p["Asistencia"] = 1 - np.exp(-p["asist_esp"])
    p["Gol o asistencia"] = 1 - np.exp(-(p["goles_esp"] + p["asist_esp"]))

    # Tarjeta: tasa por 90 encogida hacia 0.15 (como si sumáramos 5 partidos promedio)
    k = 5 * 90
    rate90 = (p["amarillas"] * 90 + 0.15 * k) / (p["minutos"] + k)
    p["Tarjeta"] = (1 - np.exp(-rate90 * p["min_por_partido"] / 90)) * p["disp"]

    cols = ["jugador", "pos", "disp", "min_por_partido", "goles", "xg", "penales",
            "Anota", "Anota 2+", "Asistencia", "Gol o asistencia", "Tarjeta"]

    # Remates: cuota del jugador en el peligro del equipo (80% threat + 20% xG)
    if team_shots is not None:
        t_tot = max(p["threat"].sum(), 1e-6)
        share = 0.8 * p["threat"] / t_tot + 0.2 * p["xg"] / max(p["xg"].sum(), 1e-6)
        p["remates_esp"] = team_shots * share * p["disp"]
        p["Remates 1+"] = _poisson_at_least(p["remates_esp"], 1)
        p["Remates 2+"] = _poisson_at_least(p["remates_esp"], 2)
        p["Remates 3+"] = _poisson_at_least(p["remates_esp"], 3)
        cols += ["remates_esp", "Remates 1+", "Remates 2+", "Remates 3+"]
        if team_sot is not None:
            p["a_puerta_esp"] = team_sot * share * p["disp"]
            p["A puerta 1+"] = _poisson_at_least(p["a_puerta_esp"], 1)
            p["A puerta 2+"] = _poisson_at_least(p["a_puerta_esp"], 2)
            cols += ["a_puerta_esp", "A puerta 1+", "A puerta 2+"]

    # Tacleadas: tasa por 90 encogida hacia la media de su posición (5 partidos de peso)
    if p["tacleadas"].sum() > 0:
        allp = players[players["minutos"] > 0]
        pos_rate = (allp.groupby("pos")["tacleadas"].sum() * 90 / allp.groupby("pos")["minutos"].sum()).to_dict()
        prior = p["pos"].map(pos_rate).fillna(1.0)
        k = 5 * 90
        rate90 = (p["tacleadas"] * 90 + prior * k) / (p["minutos"] + k)
        p["tacleadas_esp"] = rate90 * p["min_por_partido"] / 90 * p["disp"]
        p["Tacleadas 1+"] = _poisson_at_least(p["tacleadas_esp"], 1)
        p["Tacleadas 2+"] = _poisson_at_least(p["tacleadas_esp"], 2)
        p["Tacleadas 3+"] = _poisson_at_least(p["tacleadas_esp"], 3)
        cols += ["tacleadas_esp", "Tacleadas 1+", "Tacleadas 2+", "Tacleadas 3+"]
    key = sort_by if sort_by in p.columns else "Anota"
    return p.sort_values(key, ascending=False)[cols].head(top).reset_index(drop=True)
