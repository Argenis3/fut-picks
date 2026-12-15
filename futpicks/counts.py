"""Modelos para córners y tarjetas.

Usamos la misma idea que el modelo de goles: el número de córners (o tarjetas)
de un equipo en un partido depende de su tendencia "a favor" y de la tendencia
"en contra" del rival.

    córners_local     ~ media lam = exp(base + home + for[local]     + against[visitante])
    córners_visitante ~ media mu  = exp(base +        for[visitante] + against[local])

Para córners, for = cuánto genera (equipos que atacan por banda y centran
mucho) y against = cuánto concede. Para tarjetas, for = cuánto se hace
amonestar y against = cuánto provoca que el rival vea tarjetas.

Diferencias con el modelo de goles:

1. No hay corrección rho (eso es específico de marcadores bajos de goles).
2. La distribución final es BINOMIAL NEGATIVA, no Poisson. Córners y sobre
   todo tarjetas tienen más varianza que un Poisson: un árbitro estricto o un
   partido caliente disparan las tarjetas. La binomial negativa tiene un
   parámetro extra (alpha) que absorbe esa dispersión:
        varianza = media + alpha * media^2
   Con alpha = 0 vuelve a ser Poisson. alpha se estima de los residuos.

Los parámetros for/against se ajustan con una verosimilitud de Poisson (más
simple y estable); para medias, Poisson y binomial negativa dan estimaciones
casi idénticas. La dispersión solo entra al convertir medias en probabilidades.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import nbinom, poisson

from .config import DEFAULT_XI

STATS = {
    # nombre: (columna local, columna visitante, función que arma el conteo)
    "corners": lambda d: (d["hc"], d["ac"]),
    # Tarjetas = amarillas + rojas (así cuentan la mayoría de casas "total de tarjetas")
    "cards": lambda d: (d["hy"] + d["hr"], d["ay"] + d["ar"]),
    "shots": lambda d: (d["hsh"], d["ash"]),     # remates totales
    "sot": lambda d: (d["hst"], d["ast"]),       # remates a puerta
    "fouls": lambda d: (d["hf"], d["af"]),       # faltas cometidas
}


# Penalización mucho más fuerte que en goles. En backtests 2024-2026 (6 ligas)
# la señal por equipo en córners es débil: encoger fuerte hacia el promedio
# de la liga fue lo que mejor pronosticó. En tarjetas la señal es algo mayor.
DEFAULT_RIDGE = {"corners": 150.0, "cards": 50.0,
                 # Remates, remates a puerta y faltas: backtest 2024-2026 en las 5 grandes + Eredivisie
                 # (4,115 partidos). Aquí la señal por equipo es mucho más fuerte que en córners:
                 # log-loss por partido 5.80 vs 6.09 del promedio de liga en remates, 4.34 vs 4.53 a puerta.
                 "shots": 50.0, "sot": 50.0, "fouls": 100.0}

# Líneas típicas de las casas para cada estadística: (totales, por equipo)
LINES = {
    "corners": ((7.5, 8.5, 9.5, 10.5, 11.5), (3.5, 4.5, 5.5)),
    "cards": ((2.5, 3.5, 4.5, 5.5), (0.5, 1.5, 2.5)),
    "shots": ((20.5, 22.5, 24.5, 26.5, 28.5), (9.5, 11.5, 13.5, 15.5)),
    "sot": ((6.5, 7.5, 8.5, 9.5, 10.5), (2.5, 3.5, 4.5, 5.5)),
    "fouls": ((19.5, 21.5, 23.5, 25.5), (9.5, 10.5, 11.5, 12.5)),
}


@dataclass
class CountModel:
    stat: str = "corners"
    xi: float = DEFAULT_XI
    ridge: float | None = None  # None => valor afinado por backtest para cada estadística
    max_count: int = 60  # los remates por equipo pasan de 30 a veces

    teams: list[str] = field(default_factory=list)
    off: np.ndarray | None = None   # tendencia a favor
    dfn: np.ndarray | None = None   # tendencia en contra
    base: float = 0.0
    home_adv: float = 0.0
    alpha: float = 0.0              # dispersión de la binomial negativa por equipo
    n_matches: int = 0

    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None) -> "CountModel":
        if self.ridge is None:
            self.ridge = DEFAULT_RIDGE[self.stat]
        x_all, y_all = STATS[self.stat](matches)
        df = matches.assign(_x=x_all, _y=y_all).dropna(subset=["_x", "_y"])
        as_of = pd.Timestamp(as_of) if as_of is not None else df["date"].max() + pd.Timedelta(days=1)
        df = df[df["date"] < as_of]
        if len(df) < 50:
            raise ValueError(f"Sin datos suficientes de {self.stat} ({len(df)} partidos)")

        self.teams = sorted(set(df["home"]) | set(df["away"]))
        idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = df["home"].map(idx).to_numpy()
        a = df["away"].map(idx).to_numpy()
        x = df["_x"].to_numpy(float)
        y = df["_y"].to_numpy(float)
        w = np.exp(-self.xi * (as_of - df["date"]).dt.days.to_numpy(float))
        w = w / w.mean()

        def f(p):
            off, dfn, base, home = p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]
            log_lam = base + home + off[h] + dfn[a]
            log_mu = base + off[a] + dfn[h]
            lam, mu = np.exp(log_lam), np.exp(log_mu)
            ll = np.sum(w * (x * log_lam - lam + y * log_mu - mu))
            pen = self.ridge * (np.sum(off ** 2) + np.sum(dfn ** 2))
            g_lam, g_mu = w * (x - lam), w * (y - mu)
            g_off = np.bincount(h, g_lam, n) + np.bincount(a, g_mu, n) - 2 * self.ridge * off
            g_dfn = np.bincount(a, g_lam, n) + np.bincount(h, g_mu, n) - 2 * self.ridge * dfn
            grad = np.concatenate([g_off, g_dfn, [g_lam.sum() + g_mu.sum(), g_lam.sum()]])
            return -(ll - pen), -grad

        p0 = np.concatenate([np.zeros(2 * n), [np.log(max((x.mean() + y.mean()) / 2, 0.1)), 0.0]])
        res = minimize(f, p0, jac=True, method="L-BFGS-B")
        p = res.x
        self.off, self.dfn = p[:n], p[n:2 * n]
        self.base, self.home_adv = float(p[2 * n]), float(p[2 * n + 1])
        self.n_matches = len(df)

        # Dispersión por método de momentos: E[(y-m)^2 - m] = alpha * m^2
        lam = np.exp(self.base + self.home_adv + self.off[h] + self.dfn[a])
        mu = np.exp(self.base + self.off[a] + self.dfn[h])
        m = np.concatenate([lam, mu])
        c = np.concatenate([x, y])
        ww = np.concatenate([w, w])
        self.alpha = float(max(0.0, np.sum(ww * ((c - m) ** 2 - m)) / np.sum(ww * m ** 2)))
        return self

    def expected(self, home: str, away: str) -> tuple[float, float]:
        idx = {t: i for i, t in enumerate(self.teams)}
        oh = self.off[idx[home]] if home in idx else 0.0
        dh = self.dfn[idx[home]] if home in idx else 0.0
        oa = self.off[idx[away]] if away in idx else 0.0
        da = self.dfn[idx[away]] if away in idx else 0.0
        return (float(np.exp(self.base + self.home_adv + oh + da)), float(np.exp(self.base + oa + dh)))

    def pmf(self, mean: float) -> np.ndarray:
        """Distribución de probabilidad de 0..max_count para una media dada."""
        k = np.arange(self.max_count + 1)
        if self.alpha < 1e-6:
            p = poisson.pmf(k, mean)
        else:
            # Parametrización de scipy: n = 1/alpha, p = n / (n + media)
            r = 1 / self.alpha
            p = nbinom.pmf(k, r, r / (r + mean))
        return p / p.sum()

    def matrix(self, home: str, away: str) -> np.ndarray:
        lam, mu = self.expected(home, away)
        return np.outer(self.pmf(lam), self.pmf(mu))

    def ratings(self) -> pd.DataFrame:
        return pd.DataFrame({
            "equipo": self.teams,
            "a_favor_esp": np.exp(self.base + self.off),
            "en_contra_esp": np.exp(self.base + self.dfn),
        }).sort_values("a_favor_esp", ascending=False).reset_index(drop=True)


def count_markets(m: np.ndarray, stat: str) -> dict[str, float]:
    """Mercados a partir de la matriz conjunta (fila = local, columna = visitante)."""
    n = m.shape[0]
    i, j = np.indices((n, n))
    total = i + j
    lines_total, lines_team = LINES[stat]
    out: dict[str, float] = {}
    for line in lines_total:
        out[f"Total Over {line}"] = m[total > line].sum()
        out[f"Total Under {line}"] = m[total < line].sum()
    for line in lines_team:
        out[f"Local Over {line}"] = m[i > line].sum()
        out[f"Visitante Over {line}"] = m[j > line].sum()
    out["Más: Local"] = m[i > j].sum()
    out["Más: Empate"] = m[i == j].sum()
    out["Más: Visitante"] = m[i < j].sum()
    return {k: float(v) for k, v in out.items()}
