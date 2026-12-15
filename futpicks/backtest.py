"""Backtest walk-forward: ¿el modelo habría ganado dinero en el pasado?

"Walk-forward" significa simular exactamente lo que habría pasado en la vida
real: cada semana se reajusta el modelo SOLO con partidos anteriores a esa
semana, se predicen los partidos de la semana y se apuesta donde haya valor.
Nunca se usa información del futuro.

Métricas que importan (en orden de confianza):

1. Log-loss del modelo vs. del mercado: ¿quién pronostica mejor? Si el mercado
   tiene menor log-loss (lo normal), el modelo solo no basta.
2. CLV (closing line value): ¿la cuota que tomamos era mejor que la de cierre?
   Es el indicador más fiable de habilidad real con pocas apuestas, porque el
   cierre es la estimación más eficiente del mercado.
3. ROI: lo que todos miran, pero con pocos cientos de apuestas es mayormente ruido.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .markets import markets_from_matrix
from .model import DixonColes
from .picks import CLOSE_COLS, MARKET_GROUPS
from .value import devig_multiplicative


def walk_forward(
    matches: pd.DataFrame,
    test_start: str | pd.Timestamp,
    test_end: str | pd.Timestamp | None = None,
    refit_days: int = 7,
    train_years: float = 3.0,
    xi: float | None = None,
    progress=None,
    model_kw: dict | None = None,
) -> pd.DataFrame:
    """Devuelve una fila por (partido, selección) con probabilidades y resultado.

    Se separa la parte cara (ajustar modelos) de la barata (decidir apuestas con
    umbrales) para que la interfaz pueda mover los umbrales sin reajustar nada.
    """
    df = matches.dropna(subset=["hg", "ag"]).sort_values("date").reset_index(drop=True)
    test_start = pd.Timestamp(test_start)
    test_end = pd.Timestamp(test_end) if test_end is not None else df["date"].max() + pd.Timedelta(days=1)
    windows = pd.date_range(test_start, test_end, freq=f"{refit_days}D")
    rows = []
    for k, w0 in enumerate(windows):
        w1 = w0 + pd.Timedelta(days=refit_days)
        test = df[(df["date"] >= w0) & (df["date"] < w1)]
        if test.empty:
            continue
        train = df[(df["date"] < w0) & (df["date"] >= w0 - pd.Timedelta(days=int(365 * train_years)))]
        kw = dict(model_kw or {})
        if xi is not None:
            kw["xi"] = xi
        model = DixonColes(**kw)
        try:
            model.fit(train, as_of=w0)
        except ValueError:
            continue
        for _, r in test.iterrows():
            probs = markets_from_matrix(model.score_matrix(r["home"], r["away"]))
            hg, ag = r["hg"], r["ag"]
            outcome = {
                "1": hg > ag, "X": hg == ag, "2": hg < ag,
                "Over 2.5": hg + ag > 2.5, "Under 2.5": hg + ag < 2.5,
            }
            for _, sels in MARKET_GROUPS.items():
                odds = np.array([r[c] for _, c in sels], dtype=float)
                close = np.array([r[CLOSE_COLS[c]] for _, c in sels], dtype=float)
                # Ligas extra solo tienen cuota de cierre: se usa como cuota "tomada"
                taken = np.where(np.isfinite(odds) & (odds > 1), odds, close)
                if not np.all(np.isfinite(taken) & (taken > 1)):
                    continue
                p_mkt = devig_multiplicative(taken)
                p_close = devig_multiplicative(close) if np.all(np.isfinite(close) & (close > 1)) else [np.nan] * len(sels)
                for (name, _), o, pm, pc in zip(sels, taken, p_mkt, p_close):
                    rows.append({
                        "date": r["date"], "league": r["league"], "home": r["home"], "away": r["away"],
                        "market": name, "odds": o, "p_model": probs[name], "p_market": pm,
                        "p_close": pc, "won": bool(outcome[name]),
                        "known": model.knows(r["home"]) and model.knows(r["away"]),
                    })
        if progress:
            progress((k + 1) / len(windows))
    return pd.DataFrame(rows)


def evaluate(preds: pd.DataFrame, w_model: float = 0.5, min_ev: float = 0.03,
             min_odds: float = 1.4, max_odds: float = 5.0, markets: list[str] | None = None) -> dict:
    """Aplica una estrategia sobre las predicciones del walk-forward y resume resultados."""
    if preds.empty:
        return {"bets": pd.DataFrame(), "summary": {}, "calibration": pd.DataFrame()}
    p = preds[preds["known"]].copy()
    if markets:
        p = p[p["market"].isin(markets)]
    p["p_final"] = w_model * p["p_model"] + (1 - w_model) * p["p_market"]
    p["ev"] = p["p_final"] * p["odds"] - 1

    # Calidad de pronóstico 1X2 (independiente de las apuestas)
    x = p[p["market"].isin(["1", "X", "2"])]
    eps = 1e-12
    def logloss(col):
        return float(-np.mean(np.log(np.clip(x.loc[x["won"], col], eps, 1)))) if len(x) else np.nan

    bets = p[(p["ev"] >= min_ev) & (p["odds"] >= min_odds) & (p["odds"] <= max_odds)].copy()
    bets["profit"] = np.where(bets["won"], bets["odds"] - 1, -1.0)
    # CLV: cuánto vale nuestra cuota según la probabilidad justa de cierre
    bets["clv"] = bets["odds"] * bets["p_close"] - 1

    n = len(bets)
    summary = {
        "partidos": int(x[["date", "home"]].drop_duplicates().shape[0]),
        "logloss_modelo": logloss("p_model"),
        "logloss_mercado": logloss("p_market"),
        "logloss_mezcla": logloss("p_final"),
        "apuestas": n,
        "aciertos": float(bets["won"].mean()) if n else np.nan,
        "cuota_media": float(bets["odds"].mean()) if n else np.nan,
        "roi": float(bets["profit"].sum() / n) if n else np.nan,
        "ganancia_unidades": float(bets["profit"].sum()) if n else 0.0,
        "clv_medio": float(bets["clv"].mean()) if n and bets["clv"].notna().any() else np.nan,
        # Error estándar aproximado del ROI: con cuota ~2, cada apuesta tiene sd ~1
        "roi_error_std": float(bets["profit"].std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
    }

    # Calibración: agrupa por probabilidad predicha y compara con frecuencia real
    calib = p.assign(bin=pd.cut(p["p_model"], np.linspace(0, 1, 11)))
    calib = calib.groupby("bin", observed=True).agg(predicho=("p_model", "mean"), real=("won", "mean"), n=("won", "size")).reset_index()

    by_market = (bets.groupby("market").agg(apuestas=("profit", "size"), roi=("profit", "mean"), clv=("clv", "mean"))
                 .reset_index() if n else pd.DataFrame())
    return {"bets": bets.sort_values("date"), "summary": summary, "calibration": calib, "by_market": by_market}
