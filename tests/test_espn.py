"""Lectura de partidos de ESPN y props por jugador."""

import numpy as np
import pandas as pd

from futpicks import espn


def _p(pid, name, pos, starter, sub_in=False, sub_out=False, clocks=(), shots=0, sot=0, yc=0, fouls=0, app=1):
    return {"starter": starter, "subbedIn": sub_in, "subbedOut": sub_out,
            "athlete": {"id": pid, "displayName": name}, "position": {"abbreviation": pos},
            "plays": [{"clock": {"displayValue": c}, "substitution": True} for c in clocks],
            "stats": [{"name": "appearances", "value": app}, {"name": "totalShots", "value": shots},
                      {"name": "shotsOnTarget", "value": sot}, {"name": "yellowCards", "value": yc},
                      {"name": "redCards", "value": 0}, {"name": "foulsCommitted", "value": fouls},
                      {"name": "totalGoals", "value": 0}]}


def _summary(eid="1", date="2026-11-01T23:00Z"):
    return {"header": {"id": eid, "competitions": [{"date": date, "competitors": [
        {"homeAway": "home", "team": {"displayName": "Santos"}},
        {"homeAway": "away", "team": {"displayName": "Necaxa"}}]}]},
        "rosters": [
            {"homeAway": "home", "team": {"displayName": "Santos"}, "roster": [
                _p("1", "Nueve", "F", True, sub_out=True, clocks=["68'"], shots=4, sot=2),
                _p("2", "Cambio", "SUB", False, sub_in=True, clocks=["68'"], shots=1),
                _p("3", "Banca", "SUB", False, app=0),
                _p("4", "Medio", "CM-L", True, yc=1, fouls=3)]},
            {"homeAway": "away", "team": {"displayName": "Necaxa"}, "roster": [
                _p("5", "Lateral", "LB", True, sub_out=True, clocks=["45'+4'", "68'"])]}]}


def test_parse_minutes_and_stats():
    rows = pd.DataFrame(espn.parse_summary(_summary()))
    assert set(rows["jugador"]) == {"Nueve", "Cambio", "Medio", "Lateral"}  # la banca no cuenta
    r = rows.set_index("jugador")
    assert r.loc["Nueve", "minutos"] == 68 and r.loc["Nueve", "remates"] == 4
    assert r.loc["Cambio", "minutos"] == 22 and not r.loc["Cambio", "titular"]
    assert r.loc["Medio", "minutos"] == 90 and r.loc["Medio", "amarillas"] == 1
    assert r.loc["Lateral", "rival"] == "Santos"
    assert espn.pos_group("CD-L") == "D" and espn.pos_group("F") == "F" and espn.pos_group("SUB") is None


def test_rates_and_props():
    rows = []
    for k in range(20):
        s = _summary(eid=str(k), date=(pd.Timestamp("2026-08-01") + pd.Timedelta(days=7 * k)).strftime("%Y-%m-%dT20:00Z"))
        rows += espn.parse_summary(s)
    log = pd.DataFrame(rows)
    log["date"] = pd.to_datetime(log["date"])
    rates = espn.player_rates(log)
    nine = rates.set_index("jugador").loc["Nueve"]
    # 4 remates en 68 minutos = 5.3 por 90; con 20 partidos casi no se encoge
    assert 4.5 < nine["remates_90"] < 5.3
    props = espn.match_props(rates, "Santos")
    assert props.iloc[0]["jugador"] == "Nueve"
    row = props.set_index("jugador").loc["Nueve"]
    assert row["Remates 1+"] > row["Remates 2+"] > row["Remates 3+"] > 0
    assert row["A puerta 1+"] < row["Remates 1+"]
    medio = props.set_index("jugador").loc["Medio"]
    assert medio["Tarjeta"] > row["Tarjeta"]  # el que se lleva amarillas
    assert espn.espn_team("Santos Laguna", rates) == "Santos"
