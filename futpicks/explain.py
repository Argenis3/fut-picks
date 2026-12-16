"""El porqué de cada pick, en español llano.

Un pick con valor es solo una cuenta: la probabilidad que calculamos es mayor
que la que paga la cuota. Pero detrás de esa cuenta hay razones (qué tan
fuerte es cada equipo, cómo vienen, cuánto confiamos en el modelo en esa
competición) y advertencias (equipos sin historial, diferencias enormes con
el mercado). Este módulo arma ese razonamiento para mostrarlo junto al pick.
"""

from __future__ import annotations

import pandas as pd

from .model import DixonColes

_LETTER = {1: "G", 0: "E", -1: "P"}


def recent_form(history: pd.DataFrame, team: str, n: int = 5) -> str | None:
    """Últimos n resultados del equipo, del más viejo al más reciente: 'G E P G G'."""
    if history is None or history.empty:
        return None
    h = history[(history["home"] == team) | (history["away"] == team)].dropna(subset=["hg", "ag"])
    h = h.sort_values("date").tail(n)
    if h.empty:
        return None
    out = []
    for _, r in h.iterrows():
        gf, gc = (r["hg"], r["ag"]) if r["home"] == team else (r["ag"], r["hg"])
        out.append(_LETTER[(gf > gc) - (gf < gc)])
    return " ".join(out)


def _rank(model: DixonColes, team: str) -> tuple[int, int] | None:
    if not model.knows(team):
        return None
    r = model.ratings()
    pos = r.index[r["equipo"] == team]
    return (int(pos[0]) + 1, len(r)) if len(pos) else None


def explain_pick(model: DixonColes, home: str, away: str, market: str, odds: float,
                 p_model: float, p_market: float, p_final: float, w_model: float,
                 is_cup: bool = False, team_league: dict[str, str] | None = None,
                 league_names: dict[str, str] | None = None,
                 form: dict[str, str | None] | None = None,
                 backtest_gain: float | None = None, domestic: bool = False) -> list[str]:
    """Devuelve una lista de frases cortas: primero el porqué, al final las advertencias."""
    why, warn = [], []
    implied = 1 / odds
    ev = p_final * odds - 1
    why.append(
        f"El modelo da {p_model:.0%} y el mercado (sin margen) {p_market:.0%}. Con el peso de esta competición "
        f"({w_model:.0%} modelo) la probabilidad final es {p_final:.1%}, y la cuota {odds:.2f} paga como si fuera "
        f"{implied:.1%}: de ahí el EV de {ev:+.1%}."
    )
    lam, mu = model.expected_goals(home, away)
    why.append(f"Goles esperados: {home} {lam:.2f} - {mu:.2f} {away}.")

    scope = ("en el país" if domestic else "en Europa") if is_cup else "en la liga"
    parts = []
    for t in (home, away):
        rk = _rank(model, t)
        if rk:
            lg = ""
            if is_cup and team_league and league_names and t in team_league:
                lg = f", juega en {league_names.get(team_league[t], team_league[t])}"
            parts.append(f"{t} es {rk[0]}º de {rk[1]} {scope} por fuerza{lg}")
    if parts:
        why.append(". ".join(parts) + ".")

    if form:
        fs = [f"{t}: {f}" for t, f in form.items() if f]
        if fs:
            why.append("Últimos 5 (G/E/P, del más viejo al más reciente): " + "; ".join(fs) + ".")

    # Advertencias
    for t in (home, away):
        if not model.knows(t):
            warn.append(f"{t} no tiene historial en nuestros datos: el modelo lo trata como un equipo promedio "
                        + (("de las divisiones sin datos (por debajo de la más baja que tenemos)." if domestic
                            else "de 'otras ligas'.") if is_cup else "de la liga (o como recién ascendido)."))
        elif is_cup and team_league is not None and t not in team_league:
            warn.append(f"{t} viene de una liga sin datos gratis: el modelo solo lo conoce por sus partidos "
                        + ("de copa." if domestic else "europeos."))
    if abs(p_model - p_market) > 0.15:
        warn.append("La diferencia entre modelo y mercado es muy grande. Casi siempre significa que el mercado sabe "
                    "algo que el modelo no (lesiones, rotaciones, alineación): revísalo antes de apostar.")
    if is_cup and domestic:
        warn.append("En copas nacionales los grandes suelen rotar y la prórroga/penales no cuentan para el 1X2: "
                    "revisa alineaciones antes de apostar.")
    if is_cup:
        warn.append("En copas no hay cuotas históricas gratis para comprobar si el modelo le gana al mercado; "
                    "el backtest de copas solo prueba que el modelo distingue bien a los equipos.")
    elif backtest_gain is not None and backtest_gain <= 0.0005:
        warn.append("En el backtest del último año de esta liga el modelo no mejoró al mercado: tómalo con cautela.")
    return why + [f"Ojo: {w}" for w in warn]
