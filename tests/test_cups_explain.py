"""Backtest de copas europeas y explicación de picks."""

import numpy as np
import pandas as pd

from futpicks import cup_backtest
from futpicks.explain import explain_pick, recent_form
from futpicks.model import DixonColes


def _domestic(league, teams, strength, start, n_rounds, rng):
    rows, day = [], pd.Timestamp(start)
    for _ in range(n_rounds):
        order = rng.permutation(teams)
        for h, a in zip(order[::2], order[1::2]):
            rows.append({"date": day, "home": h, "away": a,
                         "hg": rng.poisson(np.exp(0.3 + strength[h] - strength[a])),
                         "ag": rng.poisson(np.exp(strength[a] - strength[h]))})
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows).assign(league=league)


def _world(seed=0):
    rng = np.random.default_rng(seed)
    strong = [f"S{i}" for i in range(8)]
    weak = [f"W{i}" for i in range(8)]
    strength = {**{t: 0.4 + 0.05 * i for i, t in enumerate(strong)}, **{t: -0.4 + 0.05 * i for i, t in enumerate(weak)}}
    hist = {"E0": _domestic("E0", strong, strength, "2023-08-01", 100, rng),
            "N1": _domestic("N1", weak, strength, "2023-08-01", 100, rng)}
    cups, day = [], pd.Timestamp("2023-09-15")
    while day < pd.Timestamp("2025-06-01"):
        for h, a in zip(rng.permutation(strong + weak)[:8], rng.permutation(strong + weak)[8:]):
            cups.append({"cup": "europa-league", "date": day, "home": h, "away": a,
                         "hg": rng.poisson(np.exp(0.3 + strength[h] - strength[a])),
                         "ag": rng.poisson(np.exp(strength[a] - strength[h]))})
        day += pd.Timedelta(days=14)
    return hist, pd.DataFrame(cups)


def test_cup_backtest_beats_base_when_leagues_differ():
    hist, cups = _world()
    start = pd.Timestamp("2024-09-01")
    preds = cup_backtest.walk_forward_cups(hist, cups, start, ridge=3.0, league_ridge=1.0)
    r = cup_backtest.report(preds, "europa-league", cups[cups["date"] < start].rename(columns={"cup": "comp"}))
    assert r["partidos"] > 50
    assert r["ll_modelo"] < r["ll_base"]
    assert r["con_datos"] == 1.0


def test_recent_form_and_explanation():
    h = pd.DataFrame([
        {"date": pd.Timestamp("2025-01-01"), "home": "A", "away": "B", "hg": 2, "ag": 0},
        {"date": pd.Timestamp("2025-01-08"), "home": "C", "away": "A", "hg": 1, "ag": 1},
        {"date": pd.Timestamp("2025-01-15"), "home": "A", "away": "C", "hg": 0, "ag": 3},
    ])
    assert recent_form(h, "A") == "G E P"
    rng = np.random.default_rng(1)
    teams = ["A", "B", "C", "D"]
    m = DixonColes().fit(_domestic("E0", teams, dict(zip(teams, [0.3, 0.1, -0.1, -0.3])), "2024-01-01", 40, rng))
    lines = explain_pick(m, "A", "Z", "1", 2.0, 0.70, 0.48, 0.55, 0.3, form={"A": "G E P"}, backtest_gain=0.0)
    text = " ".join(lines)
    assert "EV de +10.0%" in text
    assert "Z no tiene historial" in text          # equipo desconocido
    assert "diferencia entre modelo y mercado" in text  # 70% vs 48%
    assert "no mejoró al mercado" in text
