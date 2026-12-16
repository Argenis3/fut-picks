"""Copas nacionales: lectura de ESPN, modelo por país, tope de "OTRA" y calendario."""

import numpy as np
import pandas as pd

from futpicks import cup_backtest, domestic
from futpicks.config import DOMESTIC_CUPS, GROUPS, LEAGUES, is_cup
from futpicks.odds_api import sport_key
from futpicks.upcoming import assemble


def _ev(home, away, hs, as_, state="post", completed=True, name="STATUS_FULL_TIME", date="2026-12-17T19:45Z"):
    return {"date": date, "status": {"type": {"state": state, "completed": completed, "name": name,
                                              "shortDetail": "FT" if completed else "12/17 - 2:45 PM"}},
            "competitions": [{"neutralSite": False, "competitors": [
                {"homeAway": "home", "team": {"displayName": home}, "score": hs},
                {"homeAway": "away", "team": {"displayName": away}, "score": as_}]}]}


def test_parse_scoreboard_90_minutes():
    data = {"events": [
        _ev("Arsenal", "Crystal Palace", "3", "1"),
        _ev("Newcastle United", "Fulham", "2", "1", name="STATUS_FINAL_AET"),     # 1-1 a los 90'
        _ev("Chelsea", "Cardiff City", "1", "1", name="STATUS_FINAL_PEN"),
        _ev("Liverpool", "Brentford", "0", "0", state="pre", completed=False),
        _ev("Spurs", "Wrexham", "0", "0", state="in", completed=False),           # en juego: fuera
    ]}
    rows = domestic.parse_scoreboard(data)
    assert len(rows) == 4
    assert (rows[0]["hg"], rows[0]["ag"]) == (3, 1)
    assert (rows[1]["hg"], rows[1]["ag"]) == (1, 1)
    assert (rows[2]["hg"], rows[2]["ag"]) == (1, 1)
    assert rows[3]["completed"] is False and rows[3]["hg"] is None


def test_config_cups():
    assert {"EFLC", "CDR", "FAC"} <= set(DOMESTIC_CUPS)
    assert all(is_cup(c) and LEAGUES[c].espn_slug and LEAGUES[c].country for c in DOMESTIC_CUPS)
    assert set(GROUPS["Copas nacionales"]) == set(DOMESTIC_CUPS)


def _league(teams, strength, rng, start="2024-08-01", rounds=60):
    rows, day = [], pd.Timestamp(start)
    for _ in range(rounds):
        order = rng.permutation(teams)
        for h, a in zip(order[::2], order[1::2]):
            rows.append({"date": day, "home": h, "away": a,
                         "hg": rng.poisson(np.exp(0.3 + strength[h] - strength[a])),
                         "ag": rng.poisson(np.exp(strength[a] - strength[h]))})
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows)


def _country(seed=0, amateur_cup=True):
    rng = np.random.default_rng(seed)
    top = [f"P{i}" for i in range(8)]
    low = [f"L{i}" for i in range(8)]
    ama = [f"A{i}" for i in range(6)]
    s = {**{t: 0.5 for t in top}, **{t: -0.1 for t in low}, **{t: -0.9 for t in ama}}
    hist = {"E0": _league(top, s, rng), "E1": _league(low, s, rng)}
    cups, day = [], pd.Timestamp("2024-09-01")
    while day < pd.Timestamp("2025-09-01"):
        pool = top + low + (ama if amateur_cup else [])
        order = rng.permutation(pool)
        for h, a in zip(order[::2], order[1::2]):
            cups.append({"cup": "EFLC", "date": day, "home": h, "away": a,
                         "hg": rng.poisson(np.exp(0.3 + s[h] - s[a])), "ag": rng.poisson(np.exp(s[a] - s[h]))})
        day += pd.Timedelta(days=21)
    return hist, pd.DataFrame(cups)


def test_domestic_model_orders_divisions_and_amateurs():
    hist, cups = _country()
    m, _ = domestic.fit_domestic(hist, cups, as_of=pd.Timestamp("2025-09-01"))
    f = {k: m.league_attack[k] - m.league_defence[k] for k in m.league_attack}
    assert f["E0"] > f["E1"] > f["OTRA"]
    # Un equipo nunca visto juega como el promedio de "OTRA": claro no favorito contra uno de primera
    lam, mu = m.expected_goals("P0", "Equipo Desconocido")
    assert lam > 2 * mu


def test_fallback_caps_unknown_league_without_cup_data():
    hist, _ = _country()
    empty = pd.DataFrame(columns=["date", "home", "away", "hg", "ag", "cup"])
    m, _ = domestic.fit_domestic(hist, empty, as_of=pd.Timestamp("2025-09-01"))
    f = {k: m.league_attack[k] - m.league_defence[k] for k in m.league_attack}
    assert f["OTRA"] <= min(f["E0"], f["E1"]) - domestic.OTHER_GAP + 1e-9
    lam_low, mu_low = m.expected_goals("P0", "L0")
    lam_unk, mu_unk = m.expected_goals("P0", "Nadie FC")
    assert lam_unk > lam_low and mu_unk < mu_low


def test_domestic_backtest_beats_base():
    hist, cups = _country(seed=1)
    start = pd.Timestamp("2025-03-01")
    preds = cup_backtest.walk_forward_cups(hist, cups, start, cup_comps=["EFLC"],
                                           post_fit=domestic.apply_fallback, **domestic.MODEL_KW)
    r = cup_backtest.report(preds, "EFLC", cups[cups["date"] < start].rename(columns={"cup": "comp"}))
    assert r["partidos"] > 20 and r["ll_modelo"] < r["ll_base"]


def test_assemble_uses_espn_calendar_and_maps_names():
    now, until = pd.Timestamp("2026-12-16 12:00"), pd.Timestamp("2026-12-20")

    def fake(code, n, u):
        return pd.DataFrame({"league": [code], "date": [pd.Timestamp("2026-12-17 20:00")],
                             "home": ["Manchester City"], "away": ["Brentford FC"]})

    fx = assemble(["EFLC"], now, until, pd.DataFrame(), {}, None,
                  domestic_tl={"EFLC": {"Man City": "E0", "Brentford": "E0"}}, dcal_loader=fake)
    assert list(fx[["home", "away"]].iloc[0]) == ["Man City", "Brentford"]
    assert not fx["has_odds"].iloc[0]


def test_upcoming_skips_undecided_ties(monkeypatch):
    rows = [{"date": "2026-12-17T20:00Z", "home": "Arsenal", "away": "Winner of Match 3", "hg": None, "ag": None,
             "completed": False, "neutral": False},
            {"date": "2026-12-18T20:00Z", "home": "Chelsea", "away": "Cardiff City", "hg": None, "ag": None,
             "completed": False, "neutral": False}]
    monkeypatch.setattr(domestic, "month_matches", lambda slug, m, today=None: rows)
    up = domestic.upcoming("EFLC", pd.Timestamp("2026-12-16"), pd.Timestamp("2026-12-20"))
    assert list(up["home"]) == ["Chelsea"]


def test_sport_key_by_title_and_inactive():
    sports = [{"key": "soccer_italy_coppa_italia_x", "group": "Soccer", "title": "Coppa Italia", "active": True},
              {"key": "soccer_england_efl_cup", "group": "Soccer", "title": "EFL Cup", "active": False}]
    assert sport_key("CIT", sports) == "soccer_italy_coppa_italia_x"
    assert sport_key("EFLC", sports) is None          # sin mercados abiertos: no gasta créditos
    assert sport_key("EFLC", None) == "soccer_england_efl_cup"
