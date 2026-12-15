"""Pruebas de la automejora (tuning) y del registro de predicciones (tracker)."""

import numpy as np
import pandas as pd
import pytest

from futpicks import tracker, tuning


def _league(n_rounds=60, seed=0):
    """Liga sintética de 10 equipos con cuotas 'justas' del verdadero modelo."""
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(10)]
    strength = dict(zip(teams, np.linspace(-0.4, 0.4, 10)))
    rows, day = [], pd.Timestamp("2024-01-06")
    for r in range(n_rounds):
        order = rng.permutation(teams)
        for h, a in zip(order[::2], order[1::2]):
            lam, mu = np.exp(0.25 + strength[h] - strength[a]), np.exp(strength[a] - strength[h])
            hg, ag = rng.poisson(lam), rng.poisson(mu)
            rows.append({"league": "E0", "date": day, "home": h, "away": a, "hg": hg, "ag": ag,
                         "odds_h": 2.3, "odds_d": 3.3, "odds_a": 3.2, "odds_over25": 1.9, "odds_under25": 1.95,
                         "close_h": 2.3, "close_d": 3.3, "close_a": 3.2, "close_over25": 1.9, "close_under25": 1.95})
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows)


@pytest.fixture(autouse=True)
def tmp_files(tmp_path, monkeypatch):
    monkeypatch.setattr(tuning, "TUNING_FILE", tmp_path / "tuning.json")
    monkeypatch.setattr(tracker, "PRED_FILE", tmp_path / "pred.csv")
    monkeypatch.setattr(tracker, "PICKS_FILE", tmp_path / "picks.csv")


def test_tune_and_staleness():
    hist = _league()
    t = tuning.tune_league("E0", hist, test_days=200)
    assert t.n_matches > 0 and t.logloss_model is not None
    assert t.xi in tuning.XI_GRID and t.ridge in tuning.RIDGE_GRID
    tuning.save(t)
    loaded = tuning.params_for("E0")
    assert loaded.xi == t.xi and loaded.tuned_at == t.tuned_at
    # Recién ajustado y sin partidos nuevos: no caduca
    assert not tuning.is_stale(loaded, hist)
    # 10+ partidos después del último usado: caduca
    newer = hist.assign(date=hist["date"] + pd.Timedelta(days=30))
    assert tuning.is_stale(loaded, pd.concat([hist, newer]))
    # Viejo: caduca
    assert tuning.is_stale(loaded, hist, now=pd.Timestamp.now() + pd.Timedelta(days=8))


def test_best_weight_prefers_market_when_model_is_noise():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(400):
        p_true = rng.dirichlet([3, 2, 2])
        res = rng.choice(3, p=p_true)
        noise = rng.dirichlet([1, 1, 1])
        for k, mk in enumerate(["1", "X", "2"]):
            rows.append({"market": mk, "p_model": noise[k], "p_market": p_true[k], "won": k == res, "known": True})
    w, _ = tuning.best_weight(pd.DataFrame(rows))
    assert w <= 0.1


def test_tracker_logs_and_scores():
    now = pd.Timestamp("2025-03-01")
    summary = pd.DataFrame([{"league": "E0", "date": pd.Timestamp("2025-03-02 15:00"), "home": "A", "away": "B",
                             "xg_home": 1.5, "xg_away": 1.0, "p_1": 0.5, "p_X": 0.3, "p_2": 0.2, "p_over25": 0.5}])
    sels = pd.DataFrame([{"league": "E0", "date": pd.Timestamp("2025-03-02 15:00"), "home": "A", "away": "B",
                          "market": m, "p_market": p} for m, p in (("1", 0.45), ("X", 0.3), ("2", 0.25))])
    tracker.log_predictions(summary, sels, {"E0": 0.3}, now=now)
    # Segunda vez el mismo partido: se reemplaza, no se duplica
    tracker.log_predictions(summary.assign(p_1=0.55, p_X=0.25), sels, {"E0": 0.3}, now=now + pd.Timedelta(hours=1))
    picks = pd.DataFrame([{"league": "E0", "date": pd.Timestamp("2025-03-02 15:00"), "home": "A", "away": "B",
                           "market": "1", "odds": 2.2, "p_model": 0.55, "p_market": 0.45, "p_final": 0.48, "ev": 0.05}])
    tracker.log_picks(picks, now=now)
    tracker.log_picks(picks.assign(odds=1.9), now=now + pd.Timedelta(hours=1))  # se queda la primera cuota
    results = pd.DataFrame([{"date": pd.Timestamp("2025-03-02"), "home": "A", "away": "B", "hg": 2, "ag": 0,
                             "close_h": 2.0}])
    s = tracker.score("E0", results)
    assert s["partidos"] == 1
    assert s["acierto_favorito"] == 1.0
    assert s["ll_modelo"] == pytest.approx(-np.log(0.55))
    assert s["picks"] == 1 and s["roi"] == pytest.approx(1.2)
    assert s["clv"] == pytest.approx(2.2 / 2.0 - 1)
