import numpy as np
import pandas as pd

from futpicks.data import NORMALIZED_COLUMNS
from futpicks.odds_api import events_to_frame
from futpicks.upcoming import attach_external_odds

NOW = pd.Timestamp("2026-12-08 10:00")
UNTIL = NOW + pd.Timedelta(days=4)


def _fx(rows):
    base = {c: [np.nan] * len(rows) for c in NORMALIZED_COLUMNS}
    base.update({
        "league": [r[0] for r in rows], "date": pd.to_datetime([r[1] for r in rows]),
        "home": [r[2] for r in rows], "away": [r[3] for r in rows],
    })
    df = pd.DataFrame(base)
    df["has_odds"] = False
    return df


EVENTS = [{
    "commence_time": "2026-12-08T20:00:00Z", "home_team": "Bayern Munich", "away_team": "Slavia Prague",
    "bookmakers": [
        {"markets": [{"key": "h2h", "outcomes": [{"name": "Bayern Munich", "price": 1.2}, {"name": "Draw", "price": 7.0},
                                                {"name": "Slavia Prague", "price": 13.0}]},
                     {"key": "totals", "outcomes": [{"name": "Over", "price": 1.4, "point": 2.5},
                                                    {"name": "Under", "price": 2.9, "point": 2.5}]}]},
        {"markets": [{"key": "h2h", "outcomes": [{"name": "Bayern Munich", "price": 1.22}, {"name": "Draw", "price": 7.4},
                                                {"name": "Slavia Prague", "price": 12.0}]}]},
    ],
}, {
    "commence_time": "2026-12-09T03:00:00Z", "home_team": "Tigres UANL", "away_team": "Club America", "bookmakers": [],
}]


def test_events_average_bookmakers():
    df = events_to_frame(EVENTS[:1], "CL")
    assert df.loc[0, "odds_h"] == 1.21 and df.loc[0, "odds_over25"] == 1.4


def test_attach_matches_by_time_when_a_name_is_unknown():
    fx = _fx([("CL", "2026-12-08 20:00", "Bayern Munich", "Slavia Praha")])
    ext = events_to_frame(EVENTS[:1], "CL")
    out = attach_external_odds(fx, ext, "CL", NOW, UNTIL, {}, {"Bayern Munich": "D1"})
    assert len(out) == 1 and out.loc[0, "has_odds"] and out.loc[0, "odds_a"] == 12.5


def test_attach_adds_new_matches_with_mapped_names():
    fx = _fx([])
    fx = fx.astype({"has_odds": bool})
    ext = events_to_frame(EVENTS[1:], "MEX")
    out = attach_external_odds(fx, ext, "MEX", NOW, UNTIL, {"MEX": ["U.A.N.L.- Tigres", "Club America"]})
    assert list(out["home"]) == ["U.A.N.L.- Tigres"] and list(out["away"]) == ["Club America"]


def test_attach_fuzzy_when_both_names_unknown():
    fx = _fx([("CL", "2026-12-09 17:45", "S. Bratislava", "Shakhtar"), ("CL", "2026-12-09 17:45", "Betis", "Como")])
    ev = [{"commence_time": "2026-12-09T17:45:00Z", "home_team": "ŠK Slovan Bratislava", "away_team": "Shakhtar Donetsk",
           "bookmakers": [{"markets": [{"key": "h2h", "outcomes": [{"name": "ŠK Slovan Bratislava", "price": 4.0},
                                                                  {"name": "Draw", "price": 3.6},
                                                                  {"name": "Shakhtar Donetsk", "price": 1.9}]}]}]}]
    out = attach_external_odds(fx, events_to_frame(ev, "CL"), "CL", NOW, UNTIL, {}, {"Betis": "SP1", "Como": "I1"})
    assert len(out) == 2
    row = out[out["home"] == "S. Bratislava"].iloc[0]
    assert row["has_odds"] and row["odds_a"] == 1.9
