"""Registro de predicciones: la memoria de la app.

El backtest dice cómo habría ido el modelo en el pasado. Este módulo dice cómo
le está yendo DE VERDAD: cada vez que abres la app se guardan las predicciones
de los próximos partidos y los picks con valor. Cuando esos partidos se juegan,
se cruzan con el resultado y con la cuota de cierre.

Dos archivos en data/:

- predictions.csv: una fila por partido con las probabilidades 1X2 y Over 2.5
  del modelo, del mercado y de la mezcla. Si abres la app varias veces antes
  del partido se queda la ÚLTIMA predicción (la más informada).
- picks_log.csv: una fila por pick con valor. Aquí se queda la PRIMERA vez que
  apareció, porque esa es la cuota que habrías podido tomar. Con ella se mide
  el CLV contra el cierre, que es la señal más honesta de si hay ventaja real.

Las métricas por competición que salen de aquí son las que alimentan la
"automejora": si en vivo la mezcla pronostica peor que el mercado, la app lo
muestra y el ajuste semanal (tuning.py) baja el peso del modelo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_DIR

PRED_FILE = DATA_DIR / "predictions.csv"
PICKS_FILE = DATA_DIR / "picks_log.csv"

KEY = ["league", "day", "home", "away"]
_EPS = 1e-12
# Columna de cierre del histórico para cada mercado de los picks
CLOSE_FOR = {"1": "close_h", "X": "close_d", "2": "close_a", "Over 2.5": "close_over25", "Under 2.5": "close_under25"}


def _read(path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"market": str, "home": str, "away": str, "league": str})
    for c in ("date", "logged_at"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def _write(df: pd.DataFrame, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def _with_day(df: pd.DataFrame) -> pd.DataFrame:
    # Se identifica el partido por el día y no por la hora: las fuentes a veces
    # difieren en la hora exacta del saque inicial.
    return df.assign(day=pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"))


def log_predictions(summary: pd.DataFrame, sels: pd.DataFrame, weights: dict[str, float],
                    now: pd.Timestamp | None = None) -> int:
    """Guarda las predicciones de partidos aún no jugados. Devuelve cuántas filas hay."""
    if summary.empty or "xg_home" not in summary:
        return 0
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    s = summary[summary["xg_home"].notna() & (pd.to_datetime(summary["date"]) > now)]
    if s.empty:
        return 0
    rows = s[["league", "date", "home", "away", "p_1", "p_X", "p_2", "p_over25"]].copy()
    # Probabilidades del mercado (sin margen) desde las selecciones, si hay cuotas
    if not sels.empty:
        mk = sels.pivot_table(index=["league", "date", "home", "away"], columns="market", values="p_market", aggfunc="first")
        mk = mk.rename(columns={"1": "m_1", "X": "m_X", "2": "m_2", "Over 2.5": "m_over25"})
        keep = [c for c in ("m_1", "m_X", "m_2", "m_over25") if c in mk.columns]
        rows = rows.merge(mk[keep].reset_index(), on=["league", "date", "home", "away"], how="left")
    for c in ("m_1", "m_X", "m_2", "m_over25"):
        if c not in rows:
            rows[c] = np.nan
    rows["w_model"] = rows["league"].map(weights).astype(float)
    rows["logged_at"] = now
    rows = _with_day(rows)

    old = _read(PRED_FILE)
    allr = pd.concat([old, rows], ignore_index=True) if not old.empty else rows
    allr = _with_day(allr).sort_values("logged_at").drop_duplicates(KEY, keep="last")
    _write(allr.drop(columns="day"), PRED_FILE)
    return len(allr)


def log_picks(value: pd.DataFrame, now: pd.Timestamp | None = None) -> None:
    if value.empty:
        return
    now = now or pd.Timestamp.now(tz="UTC").tz_localize(None)
    rows = value[["league", "date", "home", "away", "market", "odds", "p_model", "p_market", "p_final", "ev"]].copy()
    rows["logged_at"] = now
    old = _read(PICKS_FILE)
    allr = pd.concat([old, rows], ignore_index=True) if not old.empty else rows
    allr = _with_day(allr).sort_values("logged_at").drop_duplicates(KEY + ["market"], keep="first")
    _write(allr.drop(columns="day"), PICKS_FILE)


def _join_results(log: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Cruza el registro con partidos jugados (mismos nombres de equipo, mismo día ±1)."""
    if log.empty or results.empty:
        return pd.DataFrame()
    res = results.dropna(subset=["hg", "ag"]).copy()
    res["rdate"] = pd.to_datetime(res["date"]).dt.normalize()
    cols = ["home", "away", "rdate", "hg", "ag"] + [c for c in CLOSE_FOR.values() if c in res.columns]
    m = log.assign(ldate=pd.to_datetime(log["date"]).dt.normalize()).merge(res[cols], on=["home", "away"], how="inner")
    m = m[(m["rdate"] - m["ldate"]).abs() <= pd.Timedelta(days=1)]
    return m.drop_duplicates(["league", "home", "away", "ldate"])


def score(league: str, results: pd.DataFrame) -> dict:
    """Métricas en vivo de una competición: cómo acertaron las predicciones guardadas."""
    out = {"partidos": 0, "picks": 0}
    preds = _read(PRED_FILE)
    if not preds.empty:
        m = _join_results(preds[preds["league"] == league], results)
        if not m.empty:
            res = np.select([m["hg"] > m["ag"], m["hg"] == m["ag"]], ["1", "X"], "2")
            p_mod = np.choose(pd.Series(res).map({"1": 0, "X": 1, "2": 2}).to_numpy(), [m["p_1"], m["p_X"], m["p_2"]])
            p_mkt = np.choose(pd.Series(res).map({"1": 0, "X": 1, "2": 2}).to_numpy(), [m["m_1"], m["m_X"], m["m_2"]])
            w = m["w_model"].fillna(0.3).to_numpy()
            has_mkt = np.isfinite(p_mkt)
            p_fin = np.where(has_mkt, w * p_mod + (1 - w) * np.nan_to_num(p_mkt), p_mod)
            fav = np.array(["1", "X", "2"])[np.argmax(m[["p_1", "p_X", "p_2"]].to_numpy(), axis=1)]
            out.update({
                "partidos": int(len(m)),
                "acierto_favorito": float(np.mean(fav == res)),
                "ll_modelo": float(-np.mean(np.log(np.clip(p_mod, _EPS, 1)))),
                "ll_mercado": float(-np.mean(np.log(np.clip(p_mkt[has_mkt], _EPS, 1)))) if has_mkt.any() else np.nan,
                "ll_modelo_con_cuota": float(-np.mean(np.log(np.clip(p_mod[has_mkt], _EPS, 1)))) if has_mkt.any() else np.nan,
                "ll_mezcla": float(-np.mean(np.log(np.clip(p_fin[has_mkt], _EPS, 1)))) if has_mkt.any() else np.nan,
                "con_cuota": int(has_mkt.sum()),
            })
    picks = _read(PICKS_FILE)
    if not picks.empty:
        m = _join_results(picks[picks["league"] == league], results)
        if not m.empty:
            tot = m["hg"] + m["ag"]
            won = np.select(
                [m["market"] == "1", m["market"] == "X", m["market"] == "2", m["market"] == "Over 2.5"],
                [m["hg"] > m["ag"], m["hg"] == m["ag"], m["hg"] < m["ag"], tot > 2.5], tot < 2.5,
            ).astype(bool)
            profit = np.where(won, m["odds"] - 1, -1.0)
            close = np.array([r.get(CLOSE_FOR.get(r["market"], ""), np.nan) for _, r in m.iterrows()], dtype=float)
            # CLV simple: cuánto mejor fue la cuota tomada que la de cierre (sin quitar margen)
            clv = np.where(np.isfinite(close) & (close > 1), m["odds"].to_numpy() / close - 1, np.nan)
            out.update({
                "picks": int(len(m)), "picks_ganados": float(won.mean()),
                "roi": float(profit.mean()), "ganancia": float(profit.sum()),
                "clv": float(np.nanmean(clv)) if np.isfinite(clv).any() else np.nan,
            })
    return out


def pending(league: str | None = None) -> int:
    """Predicciones guardadas cuyos partidos aún no se cruzan con un resultado."""
    preds = _read(PRED_FILE)
    if preds.empty:
        return 0
    if league:
        preds = preds[preds["league"] == league]
    return int((preds["date"] > pd.Timestamp.now(tz="UTC").tz_localize(None)).sum())
