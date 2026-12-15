"""Props de remates/tacleadas, modelos de remates y veredicto de moneyline."""

import numpy as np
import pandas as pd
import pytest

from futpicks.counts import CountModel, count_markets
from futpicks.picks import moneyline_verdict
from futpicks.players import player_props


def _players():
    return pd.DataFrame([
        # jugador, equipo, pos, status, chance, minutos, titular, goles, asist, xg, xa, amarillas, threat, tacleadas
        dict(jugador="Nueve", equipo="A", pos="DEL", status="a", chance=100, minutos=1260, titular=14, goles=12,
             asist=1, xg=10.0, xa=1.0, amarillas=1, threat=600.0, tacleadas=3, recuperaciones=20, cbi=10,
             penales=True, min_por_partido=90),
        dict(jugador="Medio", equipo="A", pos="MED", status="a", chance=100, minutos=1260, titular=14, goles=2,
             asist=4, xg=2.0, xa=3.0, amarillas=3, threat=300.0, tacleadas=40, recuperaciones=80, cbi=20,
             penales=False, min_por_partido=90),
        dict(jugador="Central", equipo="A", pos="DEF", status="i", chance=0, minutos=1260, titular=14, goles=1,
             asist=0, xg=1.0, xa=0.2, amarillas=2, threat=100.0, tacleadas=25, recuperaciones=60, cbi=90,
             penales=False, min_por_partido=90),
    ])


def test_player_shots_and_tackles():
    p = player_props(_players(), "A", team_goals=1.5, team_shots=14.0, team_sot=5.0, sort_by="remates_esp")
    nine = p[p["jugador"] == "Nueve"].iloc[0]
    # Su cuota: 0.8 * 600/1000 + 0.2 * 10/13 = 0.634 -> ~8.9 remates esperados
    assert nine["remates_esp"] == pytest.approx(14.0 * (0.8 * 0.6 + 0.2 * 10 / 13))
    assert nine["Remates 1+"] > nine["Remates 2+"] > nine["Remates 3+"]
    assert nine["A puerta 1+"] < nine["Remates 1+"]
    # Lesionado: todo en cero
    central = p[p["jugador"] == "Central"].iloc[0]
    assert central["remates_esp"] == 0 and central["Tacleadas 1+"] == 0
    medio = p[p["jugador"] == "Medio"].iloc[0]
    assert medio["tacleadas_esp"] > nine["tacleadas_esp"]
    # Sin remates del equipo no se calculan esos props
    assert "Remates 1+" not in player_props(_players(), "A", team_goals=1.5).columns


def test_shots_count_model_and_markets():
    rng = np.random.default_rng(0)
    teams = [f"T{i}" for i in range(8)]
    rows = []
    for k in range(400):
        h, a = rng.choice(teams, 2, replace=False)
        rows.append({"date": pd.Timestamp("2024-01-01") + pd.Timedelta(days=k), "home": h, "away": a,
                     "hsh": rng.poisson(14), "ash": rng.poisson(11), "hst": rng.poisson(5), "ast": rng.poisson(4),
                     "hf": rng.poisson(11), "af": rng.poisson(12)})
    df = pd.DataFrame(rows)
    for stat, total in (("shots", 25), ("sot", 9), ("fouls", 23)):
        m = CountModel(stat=stat).fit(df)
        el, ea = m.expected("T0", "T1")
        assert abs(el + ea - total) < 3
        mk = count_markets(m.matrix("T0", "T1"), stat)
        line = {"shots": 24.5, "sot": 8.5, "fouls": 23.5}[stat]
        assert mk[f"Total Over {line}"] + mk[f"Total Under {line}"] == pytest.approx(1.0, abs=1e-6)


def test_moneyline_verdict():
    yes = moneyline_verdict(0.60, 0.50, 2.10, w_model=0.3)
    assert yes["estado"] == "si" and yes["ev"] == pytest.approx((0.3 * 0.6 + 0.7 * 0.5) * 2.1 - 1)
    no = moneyline_verdict(0.45, 0.50, 1.90, w_model=0.3)
    assert no["estado"] == "no"
    out_of_range = moneyline_verdict(0.30, 0.15, 7.5, w_model=0.5, max_odds=5.0)
    assert out_of_range["estado"] == "marginal"
    none = moneyline_verdict(0.55, None, None, w_model=0.3)
    assert none["estado"] == "sin_cuota" and none["fair"] == pytest.approx(1 / 0.55)
    warned = moneyline_verdict(0.60, 0.50, 2.10, w_model=0.3, model_adds=False)
    assert "no le ganó al mercado" in warned["texto"]
