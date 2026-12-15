"""Cruza las probabilidades del modelo con las cuotas para encontrar valor.

Solo se puede calcular EV en mercados donde tenemos cuota (1X2 y Over/Under
2.5 desde football-data). Para el resto (BTTS, hándicaps, totales por equipo)
la app muestra la CUOTA JUSTA del modelo: si tu casa paga más que eso, hay valor
según el modelo. Con API-Football + clave se pueden traer cuotas de todos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .markets import markets_from_matrix
from .model import DixonColes
from .value import blend, devig_multiplicative, expected_value, kelly

# (mercado, columnas de cuota) agrupadas por "libro" para poder quitar el margen
MARKET_GROUPS = {
    "1X2": [("1", "odds_h"), ("X", "odds_d"), ("2", "odds_a")],
    "O/U 2.5": [("Over 2.5", "odds_over25"), ("Under 2.5", "odds_under25")],
}
CLOSE_COLS = {"odds_h": "close_h", "odds_d": "close_d", "odds_a": "close_a",
              "odds_over25": "close_over25", "odds_under25": "close_under25"}


def market_probs_from_row(row: pd.Series, use_close_fallback: bool = True) -> dict[str, tuple[float, float]]:
    """Para cada selección con cuota: (cuota, probabilidad justa del mercado sin margen)."""
    out = {}
    for _, sels in MARKET_GROUPS.items():
        odds = []
        for _, col in sels:
            o = row.get(col, np.nan)
            if (pd.isna(o) or o <= 1) and use_close_fallback:
                o = row.get(CLOSE_COLS[col], np.nan)
            odds.append(o)
        odds = np.array(odds, dtype=float)
        if np.any(~np.isfinite(odds)) or np.any(odds <= 1):
            continue
        fair = devig_multiplicative(odds)
        for (name, _), o, p in zip(sels, odds, fair):
            out[name] = (float(o), float(p))
    return out


def analyze_match(model: DixonColes, row: pd.Series, w_model: float = 0.5) -> tuple[dict, list[dict]]:
    """Devuelve (resumen del partido, lista de selecciones con EV)."""
    lam, mu = model.expected_goals(row["home"], row["away"])
    m = model.score_matrix(row["home"], row["away"])
    probs = markets_from_matrix(m)
    summary = {
        "league": row["league"], "date": row["date"], "home": row["home"], "away": row["away"],
        "xg_home": lam, "xg_away": mu,
        "p_1": probs["1"], "p_X": probs["X"], "p_2": probs["2"],
        "p_1X": probs["1X"], "p_X2": probs["X2"],
        "p_over25": probs["Over 2.5"], "p_btts": probs["BTTS Sí"],
        "known_teams": model.knows(row["home"]) and model.knows(row["away"]),
        "has_odds": bool(market_probs_from_row(row)),
    }
    selections = []
    for sel, (odds, p_mkt) in market_probs_from_row(row).items():
        p_mod = probs[sel]
        p = blend(p_mod, p_mkt, w_model)
        selections.append({
            **{k: summary[k] for k in ("league", "date", "home", "away")},
            "market": sel, "odds": odds, "p_model": p_mod, "p_market": p_mkt, "p_final": p,
            "edge": p - p_mkt, "ev": expected_value(p, odds), "kelly": kelly(p, odds),
        })
    return summary, selections


def analyze_fixtures(models: dict[str, DixonColes], fixtures: pd.DataFrame, w_model: float = 0.5):
    summaries, sels = [], []
    for _, row in fixtures.iterrows():
        model = models.get(row["league"])
        if model is None:
            # Sin modelo (p. ej. Arabia, sin resultados gratis): mostramos lo que dice el mercado
            mk = market_probs_from_row(row)
            if "1" in mk:
                summaries.append({
                    "league": row["league"], "date": row["date"], "home": row["home"], "away": row["away"],
                    "xg_home": np.nan, "xg_away": np.nan,
                    "p_1": mk["1"][1], "p_X": mk["X"][1], "p_2": mk["2"][1],
                    "p_1X": mk["1"][1] + mk["X"][1], "p_X2": mk["X"][1] + mk["2"][1],
                    "p_over25": mk["Over 2.5"][1] if "Over 2.5" in mk else np.nan, "p_btts": np.nan,
                    "known_teams": True, "has_odds": True, "solo_mercado": True,
                })
            continue
        s, b = analyze_match(model, row, w_model)
        summaries.append(s)
        sels.extend(b)
    return pd.DataFrame(summaries), pd.DataFrame(sels)


def filter_value(sels: pd.DataFrame, min_ev: float = 0.03, min_odds: float = 1.4, max_odds: float = 5.0) -> pd.DataFrame:
    if sels.empty:
        return sels
    f = sels[(sels["ev"] >= min_ev) & (sels["odds"] >= min_odds) & (sels["odds"] <= max_odds)]
    return f.sort_values("ev", ascending=False).reset_index(drop=True)


def moneyline_verdict(p_model: float, p_market: float | None, odds: float | None, w_model: float,
                      min_ev: float = 0.03, min_odds: float = 1.4, max_odds: float = 5.0,
                      model_adds: bool | None = None) -> dict:
    """¿Conviene apostar al ML (ganador a 90 minutos) de un equipo?

    La lógica es la misma de todos los picks, pero explicada para un solo
    mercado:
    1. Probabilidad final = mezcla modelo/mercado con el peso de la competición.
       Sin cuota de mercado, solo hay probabilidad del modelo.
    2. Cuota justa = 1 / probabilidad final. Si la casa paga más que eso, hay valor.
    3. EV = probabilidad final x cuota - 1. Se pide al menos `min_ev` y que la
       cuota esté en el rango, porque cuotas muy bajas casi no pagan y muy altas
       son donde el modelo más se equivoca.

    Devuelve un dict con `estado` ("si", "marginal", "no", "sin_cuota"), los
    números y una frase.
    """
    has_mkt = p_market is not None and odds is not None and odds > 1
    p_final = w_model * p_model + (1 - w_model) * p_market if has_mkt else p_model
    fair = 1 / p_final if p_final > 0 else float("inf")
    out = {"p_model": p_model, "p_market": p_market, "p_final": p_final, "fair": fair, "odds": odds, "ev": None}
    if not has_mkt:
        out.update(estado="sin_cuota",
                   texto=f"Sin cuota de mercado todavía. Según el modelo solo vale la pena si te pagan más de {fair:.2f}.")
        return out
    ev = p_final * odds - 1
    out["ev"] = ev
    in_range = min_odds <= odds <= max_odds
    if ev >= min_ev and in_range:
        estado, texto = "si", (f"Sí: a {odds:.2f} el EV es {ev:+.1%}. La cuota justa es {fair:.2f}, así que la casa "
                               "paga más de lo que vale.")
    elif ev >= min_ev and not in_range:
        estado, texto = "marginal", (f"EV de {ev:+.1%} pero la cuota {odds:.2f} está fuera de tu rango "
                                     f"({min_odds:.2f}-{max_odds:.2f}); ahí el modelo es menos fiable.")
    elif ev > 0:
        estado, texto = "marginal", (f"Marginal: EV de {ev:+.1%}, por debajo de tu mínimo de {min_ev:.0%}. "
                                     f"Solo si encuentras más de {fair * (1 + min_ev):.2f}.")
    else:
        estado, texto = "no", (f"No: a {odds:.2f} el EV es {ev:+.1%}. Para que valga necesitarías más de "
                               f"{fair * (1 + min_ev):.2f}.")
    if model_adds is False and estado == "si":
        texto += (" Ojo: en el backtest de esta competición el modelo no le ganó al mercado, así que este "
                  "valor es poco fiable.")
    out.update(estado=estado, texto=texto)
    return out
