"""De la matriz de marcadores a mercados de apuestas.

Una vez que tienes P[i, j] (probabilidad de cada marcador), cualquier mercado
basado en goles es solo sumar las celdas correctas. Esa es la gran ventaja de
modelar goles en vez de modelar directamente "gana/empata/pierde": con un solo
modelo salen 1X2, over/under de cualquier línea, ambos anotan, hándicaps,
marcador exacto, totales por equipo...
"""

from __future__ import annotations

import numpy as np


def _masks(n: int):
    i, j = np.indices((n, n))  # i = goles local, j = goles visitante
    return i, j


def markets_from_matrix(m: np.ndarray) -> dict[str, float]:
    n = m.shape[0]
    i, j = _masks(n)
    total = i + j
    out: dict[str, float] = {}

    out["1"] = m[i > j].sum()
    out["X"] = m[i == j].sum()
    out["2"] = m[i < j].sum()
    out["1X"] = out["1"] + out["X"]
    out["X2"] = out["X"] + out["2"]
    out["12"] = out["1"] + out["2"]

    for line in (0.5, 1.5, 2.5, 3.5, 4.5):
        out[f"Over {line}"] = m[total > line].sum()
        out[f"Under {line}"] = m[total < line].sum()

    out["BTTS Sí"] = m[(i > 0) & (j > 0)].sum()
    out["BTTS No"] = 1 - out["BTTS Sí"]

    # Totales por equipo
    for line in (0.5, 1.5, 2.5):
        out[f"Local Over {line}"] = m[i > line].sum()
        out[f"Visitante Over {line}"] = m[j > line].sum()

    # Hándicap asiático -1.5 / +1.5 (sin push, así que es una probabilidad directa)
    out["Local -1.5"] = m[(i - j) >= 2].sum()
    out["Visitante +1.5"] = 1 - out["Local -1.5"]
    out["Visitante -1.5"] = m[(j - i) >= 2].sum()
    out["Local +1.5"] = 1 - out["Visitante -1.5"]

    # Empate no válido (DNB): se devuelve la apuesta si hay empate,
    # así que la probabilidad "efectiva" es P(gana) / P(no empate).
    no_draw = 1 - out["X"]
    out["DNB Local"] = out["1"] / no_draw if no_draw > 0 else np.nan
    out["DNB Visitante"] = out["2"] / no_draw if no_draw > 0 else np.nan

    # Combinadas populares (salen directo de la matriz, sin suponer independencia)
    btts = (i > 0) & (j > 0)
    out["1 y Over 2.5"] = m[(i > j) & (total > 2.5)].sum()
    out["2 y Over 2.5"] = m[(i < j) & (total > 2.5)].sum()
    out["1 y Ambos anotan"] = m[(i > j) & btts].sum()
    out["2 y Ambos anotan"] = m[(i < j) & btts].sum()
    out["1X y Over 1.5"] = m[(i >= j) & (total > 1.5)].sum()
    out["X2 y Over 1.5"] = m[(i <= j) & (total > 1.5)].sum()
    out["1X y Under 3.5"] = m[(i >= j) & (total < 3.5)].sum()
    out["X2 y Under 3.5"] = m[(i <= j) & (total < 3.5)].sum()
    out["Ambos anotan y Over 2.5"] = m[btts & (total > 2.5)].sum()
    out["Local gana a cero"] = m[(i > j) & (j == 0)].sum()
    out["Visitante gana a cero"] = m[(i < j) & (i == 0)].sum()
    out["Local portería a cero"] = m[j == 0].sum()
    out["Visitante portería a cero"] = m[i == 0].sum()

    return {k: float(v) for k, v in out.items()}


# Cómo se agrupan los mercados en la interfaz
MARKET_GROUPS = {
    "Resultado": ["1", "X", "2", "DNB Local", "DNB Visitante"],
    "Doble oportunidad": ["1X", "X2", "12"],
    "Goles": [f"{s} {l}" for l in (0.5, 1.5, 2.5, 3.5, 4.5) for s in ("Over", "Under")],
    "Ambos anotan": ["BTTS Sí", "BTTS No"],
    "Por equipo": [f"{t} Over {l}" for t in ("Local", "Visitante") for l in (0.5, 1.5, 2.5)]
                  + ["Local portería a cero", "Visitante portería a cero", "Local gana a cero", "Visitante gana a cero"],
    "Hándicap": ["Local -1.5", "Visitante +1.5", "Visitante -1.5", "Local +1.5"],
    "Combinadas": ["1 y Over 2.5", "2 y Over 2.5", "1 y Ambos anotan", "2 y Ambos anotan", "1X y Over 1.5",
                   "X2 y Over 1.5", "1X y Under 3.5", "X2 y Under 3.5", "Ambos anotan y Over 2.5"],
}


def group_markets(probs: dict[str, float]) -> dict[str, dict[str, float]]:
    return {g: {k: probs[k] for k in keys if k in probs} for g, keys in MARKET_GROUPS.items()}


def top_scores(m: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
    flat = np.argsort(m, axis=None)[::-1][:k]
    n = m.shape[1]
    return [(f"{f // n}-{f % n}", float(m.flat[f])) for f in flat]
