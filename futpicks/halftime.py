"""Mercados de medio tiempo y segundo tiempo.

Idea: los goles de cada equipo se reparten entre los dos tiempos. En casi todas
las ligas ~44-45% de los goles caen en el primer tiempo y el resto en el
segundo (hay más cansancio, más cambios y más riesgo al final). Si el modelo
de goles dice que el local anotará lam goles en el partido, entonces:

    goles local 1T ~ Poisson(lam * f_local)
    goles local 2T ~ Poisson(lam * (1 - f_local))

y lo mismo para el visitante con su propia fracción. f se estima de los
partidos de la liga (football-data trae el marcador al descanso).

Tratamos los dos tiempos como independientes: es una simplificación (un
equipo que va perdiendo arriesga más en el 2T), pero en backtest funciona
razonablemente y permite calcular cualquier combinación, incluido el mercado
medio tiempo / final.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import poisson

from .config import DEFAULT_XI

DEFAULT_FRACTION = 0.445
N = 9  # máximo de goles por equipo y por tiempo que consideramos


@dataclass
class HalfSplit:
    f_home: float = DEFAULT_FRACTION
    f_away: float = DEFAULT_FRACTION
    n_matches: int = 0

    @classmethod
    def fit(cls, matches: pd.DataFrame, xi: float = DEFAULT_XI) -> "HalfSplit":
        """Fracción de goles del 1T, ponderada hacia lo reciente y encogida hacia 0.445."""
        if "hthg" not in matches.columns:
            return cls()
        df = matches.dropna(subset=["hg", "ag", "hthg", "htag"])
        if len(df) < 50:
            return cls()
        w = np.exp(-xi * (df["date"].max() - df["date"]).dt.days.to_numpy(float))
        prior = 200.0  # "goles imaginarios" del prior: evita valores raros con pocos datos

        def frac(ht, ft):
            return float((np.sum(w * ht) + prior * DEFAULT_FRACTION) / (np.sum(w * ft) + prior))

        return cls(frac(df["hthg"], df["hg"]), frac(df["htag"], df["ag"]), len(df))


def _pmf(mean: float) -> np.ndarray:
    p = poisson.pmf(np.arange(N + 1), mean)
    return p / p.sum()


def halftime_markets(lam: float, mu: float, split: HalfSplit) -> dict[str, dict[str, float]]:
    """Devuelve mercados agrupados: 'Primer tiempo', 'Segundo tiempo', 'Medio tiempo / Final'."""
    h1 = np.outer(_pmf(lam * split.f_home), _pmf(mu * split.f_away))          # marcador del 1T
    h2 = np.outer(_pmf(lam * (1 - split.f_home)), _pmf(mu * (1 - split.f_away)))  # goles del 2T
    i, j = np.indices(h1.shape)

    def block(m):
        t = i + j
        return {
            "1": m[i > j].sum(), "X": m[i == j].sum(), "2": m[i < j].sum(),
            "Over 0.5": m[t > 0].sum(), "Over 1.5": m[t > 1].sum(), "Under 1.5": m[t < 2].sum(),
            "Over 2.5": m[t > 2].sum(), "Ambos anotan": m[(i > 0) & (j > 0)].sum(),
            "Local anota": m[i > 0].sum(), "Visitante anota": m[j > 0].sum(),
        }

    first = {f"1T {k}": v for k, v in block(h1).items()}
    first["1T Doble oportunidad 1X"] = first["1T 1"] + first["1T X"]
    first["1T Doble oportunidad X2"] = first["1T X"] + first["1T 2"]
    second = {f"2T {k}": v for k, v in block(h2).items()}

    # Tiempo con más goles
    t1 = (i + j).ravel()
    p1 = np.bincount(t1, h1.ravel(), minlength=2 * N + 1)
    p2 = np.bincount(t1, h2.ravel(), minlength=2 * N + 1)
    joint = np.outer(p1, p2)
    a, b = np.indices(joint.shape)
    more = {"Más goles: 1T": joint[a > b].sum(), "Más goles: 2T": joint[a < b].sum(), "Más goles: igual": joint[a == b].sum()}
    second.update(more)
    second["Gol en ambos tiempos"] = (1 - h1[0, 0]) * (1 - h2[0, 0])

    # Medio tiempo / Final: combinamos marcador del 1T con goles del 2T
    res = lambda x, y: np.where(x > y, 0, np.where(x == y, 1, 2))  # 0=local,1=empate,2=visitante
    ht_res = res(i, j)
    htft = np.zeros((3, 3))
    for d2 in range(-N, N + 1):  # diferencia de goles en el 2T
        p_d2 = h2[(i - j) == d2].sum()
        if p_d2 < 1e-9:
            continue
        ft_res = res(i - j + d2, 0)
        np.add.at(htft, (ht_res.ravel(), ft_res.ravel()), h1.ravel() * p_d2)
    lab = ["1", "X", "2"]
    htft_d = {f"{lab[x]}/{lab[y]}": float(htft[x, y]) for x in range(3) for y in range(3)}

    f = lambda d: {k: float(v) for k, v in d.items()}
    return {"Primer tiempo": f(first), "Segundo tiempo": f(second), "Medio tiempo / Final": htft_d}
