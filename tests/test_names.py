import pandas as pd

from futpicks.names import match_team, unify_spellings

E0 = ["Arsenal", "Man United", "Man City", "Tottenham", "Nott'm Forest", "West Ham"]
SP1 = ["Ath Madrid", "Ath Bilbao", "Barcelona", "Espanol", "Betis", "Sociedad"]


def test_domestic_aliases_and_normalization():
    assert match_team("Man Utd", E0) == "Man United"
    assert match_team("Manchester City", E0) == "Man City"
    assert match_team("Spurs", E0) == "Tottenham"
    assert match_team("West Ham United", E0) == "West Ham"
    assert match_team("RCD Espanyol de Barcelona", SP1) == "Espanol"
    assert match_team("FC Barcelona", SP1) == "Barcelona"
    assert match_team("Atlético de Madrid", SP1) == "Ath Madrid"


def test_strict_mode_avoids_false_friends():
    cands = ["AEK", "Inter", "Legia"]
    assert match_team("AEK Athens", cands, strict=True) == "AEK"
    assert match_team("AEK Larnaca", cands, strict=True) is None
    assert match_team("Inter Escaldes", cands, strict=True) is None


def test_unify_spellings():
    df = pd.DataFrame({"home": ["Nott'm Forest", "Nott'm Forest", "Nottm Forest"], "away": ["A", "B", "C"]})
    out = unify_spellings(df)
    assert set(out["home"]) == {"Nott'm Forest"}


def test_liga_mx_and_odds_api_names():
    mex = ["Club America", "U.A.N.L.- Tigres", "U.N.A.M.- Pumas", "Guadalajara Chivas", "Toluca", "Cruz Azul"]
    assert match_team("Tigres UANL", mex) == "U.A.N.L.- Tigres"
    assert match_team("Pumas UNAM", mex) == "U.N.A.M.- Pumas"
    assert match_team("CD Guadalajara", mex) == "Guadalajara Chivas"
    assert match_team("Deportivo Toluca", mex) == "Toluca"
    assert match_team("Cruz Azul", mex) == "Cruz Azul"
