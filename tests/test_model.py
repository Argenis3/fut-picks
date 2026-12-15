"""Pruebas del núcleo matemático. Corre con:  python -m pytest"""
import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from futpicks.markets import markets_from_matrix
from futpicks.model import DixonColes, score_matrix
from futpicks.value import devig_multiplicative, expected_value, kelly


def synthetic_league(seed=0, n_teams=10, rounds=4):
    """Liga falsa con fuerzas conocidas para comprobar que el modelo las recupera."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(n_teams)]
    att = np.linspace(-0.4, 0.4, n_teams)
    dfn = -att * 0.8
    rows, day = [], pd.Timestamp("2024-01-01")
    for _ in range(rounds):
        for h in range(n_teams):
            for a in range(n_teams):
                if h == a:
                    continue
                lam = np.exp(0.1 + 0.25 + att[h] + dfn[a])
                mu = np.exp(0.1 + att[a] + dfn[h])
                rows.append({"league": "X", "date": day, "home": teams[h], "away": teams[a],
                             "hg": rng.poisson(lam), "ag": rng.poisson(mu)})
                day += pd.Timedelta(hours=8)
    return pd.DataFrame(rows), att


def test_recovers_team_order_and_home_advantage():
    df, att = synthetic_league()
    m = DixonColes(xi=0.0, ridge=0.1).fit(df)
    fitted = pd.Series(m.attack, index=m.teams)
    corr = np.corrcoef(fitted[[f"T{i}" for i in range(10)]], att)[0, 1]
    assert corr > 0.9
    assert 0.1 < m.home_adv < 0.4


def _captured_objective(df, **fit_kw):
    """Ajusta el modelo y devuelve la función objetivo que vio el optimizador."""
    import futpicks.model as mod
    captured = {}
    orig = mod.minimize

    def spy(fun, x0, **kw):
        captured["fun"], captured["n"] = fun, len(x0)
        return orig(fun, x0, **kw)

    mod.minimize = spy
    try:
        DixonColes().fit(df, **fit_kw)
    finally:
        mod.minimize = orig
    return captured["fun"], captured["n"]


@pytest.mark.parametrize("multi", [False, True])
def test_gradient_matches_numerical(multi):
    """El gradiente analítico tiene que coincidir con el numérico; si no, el optimizador va a ciegas."""
    df, _ = synthetic_league(rounds=1)
    kw = {"team_league": {f"T{i}": ("A" if i < 5 else "B") for i in range(9)}} if multi else {}
    fun, npar = _captured_objective(df, **kw)
    rng = np.random.default_rng(1)
    x = rng.normal(0, 0.2, npar)
    x[-1] = 0.05
    _, g = fun(x)
    g_num = approx_fprime(x, lambda p: fun(p)[0], 1e-6)
    if multi:
        assert np.allclose(g, g_num, rtol=1e-3, atol=1e-3)
    else:  # sin ligas, los parámetros de liga no se usan: solo comparamos el resto
        n = (npar - 5) // 2
        keep = np.r_[0:2 * n, npar - 3:npar]
        assert np.allclose(g[keep], g_num[keep], rtol=1e-3, atol=1e-3)


def test_multi_league_learns_league_gap():
    """Dos ligas idénticas por dentro, pero la liga A es más fuerte: debe notarse en los cruces."""
    rng = np.random.default_rng(3)
    rows, day = [], pd.Timestamp("2024-01-01")
    teams = {f"A{i}": 0.3 for i in range(6)} | {f"B{i}": -0.3 for i in range(6)}
    names = list(teams)
    for _ in range(6):
        for h in names:
            for a in names:
                same = h[0] == a[0]
                if h == a or (not same and rng.random() > 0.15):
                    continue
                lam = np.exp(0.25 + teams[h] - teams[a])
                mu = np.exp(teams[a] - teams[h])
                rows.append({"date": day, "home": h, "away": a, "hg": rng.poisson(lam), "ag": rng.poisson(mu)})
                day += pd.Timedelta(hours=6)
    df = pd.DataFrame(rows)
    m = DixonColes(xi=0.0).fit(df, team_league={t: t[0] for t in names})
    assert m.league_attack["A"] - m.league_attack["B"] > 0.3
    lam, mu = m.expected_goals("A0", "B0")
    assert lam > 2 * mu


def test_score_matrix_and_markets_are_consistent():
    m = score_matrix(1.6, 1.1, -0.05)
    assert m.sum() == pytest.approx(1)
    p = markets_from_matrix(m)
    assert p["1"] + p["X"] + p["2"] == pytest.approx(1)
    assert p["Over 2.5"] + p["Under 2.5"] == pytest.approx(1)
    assert p["1"] > p["2"]


def test_value_helpers():
    fair = devig_multiplicative([2.0, 3.4, 3.8])
    assert fair.sum() == pytest.approx(1)
    assert expected_value(0.55, 2.0) == pytest.approx(0.10)
    assert kelly(0.40, 2.0) == 0  # EV negativo => no apostar
    assert 0 < kelly(0.55, 2.0) <= 0.05
