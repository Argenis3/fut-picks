import numpy as np
import pandas as pd
import pytest

from futpicks.counts import CountModel, count_markets


def fake(seed=0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(8)]
    gen = np.linspace(-0.3, 0.3, 8)  # T7 genera muchos más córners que T0
    rows, day = [], pd.Timestamp("2024-01-01")
    for _ in range(4):
        for h in range(8):
            for a in range(8):
                if h != a:
                    rows.append({"date": day, "home": teams[h], "away": teams[a],
                                 "hc": rng.poisson(np.exp(1.6 + gen[h])), "ac": rng.poisson(np.exp(1.5 + gen[a])),
                                 "hy": rng.poisson(2), "ay": rng.poisson(2), "hr": 0, "ar": 0})
                    day += pd.Timedelta(hours=6)
    return pd.DataFrame(rows)


def test_corners_model_orders_teams_and_markets_sum():
    m = CountModel(stat="corners", ridge=1.0).fit(fake())
    r = m.ratings()
    assert r.iloc[0]["equipo"] == "T7"
    p = count_markets(m.matrix("T7", "T0"), "corners")
    assert p["Total Over 9.5"] + p["Total Under 9.5"] == pytest.approx(1, abs=1e-6)
    assert p["Más: Local"] + p["Más: Empate"] + p["Más: Visitante"] == pytest.approx(1, abs=1e-6)
    assert p["Más: Local"] > p["Más: Visitante"]


def test_no_data_raises():
    df = fake().assign(hc=np.nan, ac=np.nan)
    with pytest.raises(ValueError):
        CountModel(stat="corners").fit(df)
