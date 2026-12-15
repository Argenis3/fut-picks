import io

import pandas as pd

from futpicks.data import _read_csv, normalize_fd, season_code, current_season_start
from datetime import date

MAIN = b"""Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,AvgH,AvgD,AvgA,Avg>2.5,Avg<2.5,AvgCH,AvgCD,AvgCA,AvgC>2.5,AvgC<2.5
E0,16/08/2025,20:00,Liverpool,Bournemouth,4,2,H,1.30,6.0,9.5,1.6,2.4,1.28,6.2,10.0,1.55,2.5
E0,17/08/2025,14:00,Aston Villa,Newcastle,0,0,D,2.4,3.4,2.9,1.9,1.95,2.5,3.4,2.8,1.95,1.9
"""
EXTRA = b"""Country,League,Season,Date,Time,Home,Away,HG,AG,Res,PSCH,PSCD,PSCA,MaxCH,MaxCD,MaxCA,AvgCH,AvgCD,AvgCA
Mexico,Liga MX,2025/2026,12/07/2025,19:00,Puebla,Tijuana,1,1,D,2.5,3.3,2.8,2.6,3.4,2.9,2.45,3.25,2.75
"""


def test_normalize_main():
    df = normalize_fd(_read_csv(MAIN), "E0", "2526")
    assert list(df["home"]) == ["Liverpool", "Aston Villa"]
    assert df.loc[0, "odds_h"] == 1.30 and df.loc[0, "close_over25"] == 1.55
    # 20:00 hora de Londres en verano = 19:00 UTC
    assert df.loc[0, "date"] == pd.Timestamp("2025-08-16 19:00")


def test_normalize_extra_uses_closing_odds():
    df = normalize_fd(_read_csv(EXTRA), "MEX")
    assert df.loc[0, "home"] == "Puebla" and df.loc[0, "hg"] == 1
    assert pd.isna(df.loc[0, "odds_h"]) and df.loc[0, "close_h"] == 2.45
    assert df.loc[0, "season"] == "2025/2026"


def test_seasons():
    assert season_code(2026) == "2627"
    assert current_season_start(date(2026, 12, 7)) == 2026
    assert current_season_start(date(2027, 3, 1)) == 2026
