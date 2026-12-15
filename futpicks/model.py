"""Modelo Dixon-Coles con decaimiento temporal.

La idea en una frase: los goles de cada equipo en un partido siguen una
distribución de Poisson cuya media depende de lo bueno que es su ataque y de
lo malo que es la defensa rival.

    goles_local     ~ Poisson(lam)   con  lam = exp(base + home + att[local]     + def[visitante])
    goles_visitante ~ Poisson(mu)    con  mu  = exp(base +        att[visitante] + def[local])

- base: nivel medio de goles de la liga (en escala logarítmica).
- home: ventaja de local.
- att[i]: cuánto anota el equipo i por encima/debajo de la media.
- def[i]: cuánto RECIBE el equipo i por encima/debajo de la media
          (positivo = mala defensa, negativo = buena defensa).

Se usa exp(...) para que las medias siempre sean positivas y para que los
efectos sean multiplicativos: un ataque de +0.2 significa "anota ~22% más".

Dixon y Coles (1997) añadieron dos cosas a ese Poisson simple:

1. Corrección rho para marcadores bajos (0-0, 1-0, 0-1, 1-1). Dos Poisson
   independientes subestiman empates bajos; el factor tau corrige eso.
2. Ponderación temporal: un partido de hace un año informa menos que uno de
   la semana pasada. Cada partido pesa exp(-xi * días_transcurridos).

Además añadimos una penalización L2 (ridge) pequeña sobre att y def. Sirve
para dos cosas: fija la identificabilidad del modelo (sin ella podrías sumar
una constante a todos los att y restarla de base sin cambiar nada) y "encoge"
hacia la media a equipos con pocos partidos, como los recién ascendidos.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from .config import DEFAULT_XI, MAX_GOALS

RHO_BOUND = 0.25


@dataclass
class DixonColes:
    xi: float = DEFAULT_XI
    ridge: float = 3.0          # fuerza de la penalización L2 sobre att/def (afinado por backtest)
    # Prior para equipos "nuevos" (ascendidos): en vez de encogerlos hacia el
    # promedio de la liga, se encogen hacia un equipo algo peor que el promedio.
    # Históricamente los ascendidos anotan menos y reciben más.
    promoted_att: float = -0.15
    promoted_def: float = 0.15
    new_team_days: int = 300    # si su primer partido en los datos es más reciente que esto => "nuevo"
    max_goals: int = MAX_GOALS

    # Se rellenan al ajustar:
    teams: list[str] = field(default_factory=list)
    attack: np.ndarray | None = None
    defence: np.ndarray | None = None
    base: float = 0.0
    home_adv: float = 0.0
    rho: float = 0.0
    n_matches: int = 0
    fitted_at: pd.Timestamp | None = None
    is_new: np.ndarray | None = None
    # Solo para el modelo conjunto europeo: fuerza media de cada liga
    league_ridge: float = 0.1
    team_league: dict[str, str] | None = None
    league_attack: dict[str, float] = field(default_factory=dict)
    league_defence: dict[str, float] = field(default_factory=dict)
    unknown_league: str = "OTRA"

    # ------------------------------------------------------------------ #
    # Ajuste
    # ------------------------------------------------------------------ #
    def fit(self, matches: pd.DataFrame, as_of: pd.Timestamp | None = None,
            team_league: dict[str, str] | None = None) -> "DixonColes":
        """Ajusta el modelo con partidos jugados ANTES de `as_of`.

        `as_of` es clave para el backtest: el modelo nunca debe ver resultados
        posteriores al momento en que "hace" la predicción (fuga de información).

        `team_league` (opcional) activa el modo "varias ligas a la vez": cada
        equipo pertenece a una liga y cada liga tiene su propio nivel de ataque
        y defensa. Así el ataque del Celtic se mide contra la liga escocesa, y
        el nivel de la liga escocesa frente a la inglesa se aprende de los
        partidos de copas europeas entre equipos de ambas. Los equipos de ligas
        que no tenemos (Slavia, Shakhtar...) caen en una liga "OTRA".
        """
        df = matches.dropna(subset=["hg", "ag"])
        as_of = pd.Timestamp(as_of) if as_of is not None else df["date"].max() + pd.Timedelta(days=1)
        df = df[df["date"] < as_of]
        if len(df) < 30:
            raise ValueError(f"Muy pocos partidos para ajustar ({len(df)})")

        self.teams = sorted(set(df["home"]) | set(df["away"]))
        idx = {t: i for i, t in enumerate(self.teams)}
        n = len(self.teams)
        h = df["home"].map(idx).to_numpy()
        a = df["away"].map(idx).to_numpy()
        x = df["hg"].to_numpy(dtype=float)
        y = df["ag"].to_numpy(dtype=float)
        days = (as_of - df["date"]).dt.days.to_numpy(dtype=float)
        w = np.exp(-self.xi * days)
        w = w / w.mean()  # normalizar ayuda a que ridge tenga la misma fuerza con más o menos datos

        # Centro del prior por equipo: 0 para los de siempre, "ascendido" para los nuevos.
        # Solo tiene sentido si los datos cubren más que la ventana de "nuevo".
        first_seen = pd.concat([df[["home", "date"]].rename(columns={"home": "t"}),
                                df[["away", "date"]].rename(columns={"away": "t"})]).groupby("t")["date"].min()
        span_ok = (as_of - df["date"].min()).days > self.new_team_days * 1.5
        is_new = np.array([span_ok and (as_of - first_seen[t]).days < self.new_team_days for t in self.teams])
        # Ligas (modo conjunto). Con una sola liga G=1 y todo funciona igual que antes.
        self.team_league = team_league
        tl = [(team_league or {}).get(t, self.unknown_league) if team_league else "_" for t in self.teams]
        leagues = sorted(set(tl))
        G = len(leagues)
        gi = np.array([leagues.index(x) for x in tl])
        multi = team_league is not None
        if multi:  # el prior de "ascendido" solo aplica a equipos de ligas conocidas
            is_new &= np.array([x != self.unknown_league for x in tl])
        att_c = np.where(is_new, self.promoted_att, 0.0)
        def_c = np.where(is_new, self.promoted_def, 0.0)

        # Máscaras de los cuatro marcadores que corrige tau
        m00 = (x == 0) & (y == 0)
        m01 = (x == 0) & (y == 1)
        m10 = (x == 1) & (y == 0)
        m11 = (x == 1) & (y == 1)

        def unpack(p):
            k = 2 * n + 2 * G
            return p[:n], p[n:2 * n], p[2 * n:2 * n + G], p[2 * n + G:k], p[k], p[k + 1], p[k + 2]

        def neg_loglik_and_grad(p):
            att_t, dfn_t, latt, ldef, base, home, rho = unpack(p)
            if not multi:
                latt = ldef = np.zeros(G)
            att = att_t + latt[gi]   # fuerza efectiva = equipo + liga
            dfn = dfn_t + ldef[gi]
            log_lam = base + home + att[h] + dfn[a]
            log_mu = base + att[a] + dfn[h]
            lam, mu = np.exp(log_lam), np.exp(log_mu)

            # tau y sus derivadas (solo distintas de 1/0 en los 4 marcadores bajos)
            tau = np.ones_like(lam)
            tau[m00] = 1 - lam[m00] * mu[m00] * rho
            tau[m01] = 1 + lam[m01] * rho
            tau[m10] = 1 + mu[m10] * rho
            tau[m11] = 1 - rho
            tau = np.clip(tau, 1e-10, None)

            # log-verosimilitud de Poisson sin el término log(x!) (no depende de parámetros)
            ll = w * (np.log(tau) + x * log_lam - lam + y * log_mu - mu)

            # Derivadas respecto a log_lam y log_mu (regla de la cadena)
            dtau_dloglam = np.zeros_like(lam)
            dtau_dlogmu = np.zeros_like(lam)
            dtau_drho = np.zeros_like(lam)
            dtau_dloglam[m00] = -lam[m00] * mu[m00] * rho
            dtau_dlogmu[m00] = -lam[m00] * mu[m00] * rho
            dtau_drho[m00] = -lam[m00] * mu[m00]
            dtau_dloglam[m01] = lam[m01] * rho
            dtau_drho[m01] = lam[m01]
            dtau_dlogmu[m10] = mu[m10] * rho
            dtau_drho[m10] = mu[m10]
            dtau_drho[m11] = -1.0

            g_lam = w * (x - lam + dtau_dloglam / tau)
            g_mu = w * (y - mu + dtau_dlogmu / tau)
            g_rho = np.sum(w * dtau_drho / tau)

            g_att = np.bincount(h, g_lam, n) + np.bincount(a, g_mu, n)
            g_def = np.bincount(a, g_lam, n) + np.bincount(h, g_mu, n)
            g_base = g_lam.sum() + g_mu.sum()
            g_home = g_lam.sum()

            # La derivada respecto al nivel de una liga es la suma de las de sus equipos
            g_latt = np.bincount(gi, g_att, G) if multi else np.zeros(G)
            g_ldef = np.bincount(gi, g_def, G) if multi else np.zeros(G)

            # Penalización ridge: equipos hacia el nivel de su liga, ligas (suave) hacia 0
            pen = self.ridge * (np.sum((att_t - att_c) ** 2) + np.sum((dfn_t - def_c) ** 2))
            pen += self.league_ridge * (np.sum(latt ** 2) + np.sum(ldef ** 2))
            g_att = g_att - 2 * self.ridge * (att_t - att_c)
            g_def = g_def - 2 * self.ridge * (dfn_t - def_c)
            g_latt = g_latt - 2 * self.league_ridge * latt
            g_ldef = g_ldef - 2 * self.league_ridge * ldef

            value = -(ll.sum() - pen)
            grad = -np.concatenate([g_att, g_def, g_latt, g_ldef, [g_base, g_home, g_rho]])
            return value, grad

        p0 = np.concatenate([att_c, def_c, np.zeros(2 * G), [np.log(max(x.mean(), 0.1)) * 0.5 + np.log(max(y.mean(), 0.1)) * 0.5, 0.25, -0.05]])
        bounds = [(None, None)] * (2 * n + 2 * G + 2) + [(-RHO_BOUND, RHO_BOUND)]
        res = minimize(neg_loglik_and_grad, p0, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 2000})
        att_t, dfn_t, latt, ldef, base, home, rho = unpack(res.x)
        if not multi:
            latt = ldef = np.zeros(G)
        self.is_new = is_new
        # Guardamos la fuerza efectiva (equipo + liga): así predecir no cambia
        self.attack, self.defence = att_t + latt[gi], dfn_t + ldef[gi]
        self.league_attack = {lg: float(latt[i]) for i, lg in enumerate(leagues)} if multi else {}
        self.league_defence = {lg: float(ldef[i]) for i, lg in enumerate(leagues)} if multi else {}
        self.base, self.home_adv, self.rho = float(base), float(home), float(rho)
        self.n_matches = len(df)
        self.fitted_at = as_of
        return self

    # ------------------------------------------------------------------ #
    # Predicción
    # ------------------------------------------------------------------ #
    def expected_goals(self, home: str, away: str) -> tuple[float, float]:
        """Goles esperados (lam, mu).

        Un equipo desconocido se trata como promedio (att=def=0), o como el
        promedio de la liga "OTRA" en el modelo conjunto europeo.
        """
        idx = {t: i for i, t in enumerate(self.teams)}
        ua = self.league_attack.get(self.unknown_league, 0.0)
        ud = self.league_defence.get(self.unknown_league, 0.0)
        ah = self.attack[idx[home]] if home in idx else ua
        dh = self.defence[idx[home]] if home in idx else ud
        aa = self.attack[idx[away]] if away in idx else ua
        da = self.defence[idx[away]] if away in idx else ud
        lam = np.exp(self.base + self.home_adv + ah + da)
        mu = np.exp(self.base + aa + dh)
        return float(lam), float(mu)

    def score_matrix(self, home: str, away: str) -> np.ndarray:
        """Matriz P[i, j] = probabilidad de que el marcador final sea i-j."""
        lam, mu = self.expected_goals(home, away)
        return score_matrix(lam, mu, self.rho, self.max_goals)

    def ratings(self) -> pd.DataFrame:
        """Tabla legible de fuerza de equipos (goles esperados contra un rival promedio en campo neutral)."""
        df = pd.DataFrame({
            "equipo": self.teams,
            "ataque": self.attack,
            "defensa": self.defence,
        })
        df["goles_a_favor_esp"] = np.exp(self.base + df["ataque"])
        df["goles_en_contra_esp"] = np.exp(self.base + df["defensa"])
        df["fuerza"] = df["ataque"] - df["defensa"]
        return df.sort_values("fuerza", ascending=False).reset_index(drop=True)

    def knows(self, team: str) -> bool:
        return team in self.teams


def score_matrix(lam: float, mu: float, rho: float, max_goals: int = MAX_GOALS) -> np.ndarray:
    goals = np.arange(max_goals + 1)
    # Producto exterior de dos Poisson independientes...
    m = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, mu))
    # ...corregido en los cuatro marcadores bajos
    m[0, 0] *= 1 - lam * mu * rho
    m[0, 1] *= 1 + lam * rho
    m[1, 0] *= 1 + mu * rho
    m[1, 1] *= 1 - rho
    m = np.clip(m, 0, None)
    return m / m.sum()  # renormalizar (se pierde algo de masa al cortar en max_goals)
