"""Backtest de las copas europeas (Champions, Europa League y Conference League).

En las ligas el backtest compara el modelo contra la cuota del mercado, porque
football-data trae cuotas históricas. En las copas no hay cuotas históricas
gratis, así que la comparación es contra dos referencias más modestas pero
honestas:

- "Base": predecir siempre la frecuencia histórica de 1/X/2 (y de Over 2.5)
  de esa copa. Un modelo que no gana a esto no sabe nada de los equipos.
- La calibración: si el modelo dice 60%, ¿gana el favorito ~60% de las veces?

El método es el mismo walk-forward de siempre: cada 28 días se reajusta el
modelo europeo (todas las ligas + copas) solo con partidos anteriores y se
predicen los partidos de copa de esas 4 semanas.

Además se separa el resultado según cuántos de los dos equipos juegan en una
liga que tenemos. En Conference League muchos equipos vienen de ligas sin
datos gratis (Chipre, Croacia, Serbia, Chequia...); el modelo solo los conoce
por sus partidos europeos y los trata como "otras ligas". Ahí el modelo es
más débil, y conviene saberlo.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .europe import build_dataset
from .markets import markets_from_matrix
from .model import DixonColes

CUP_NAME = {"champions-league": "Champions League", "europa-league": "Europa League",
            "conference-league": "Conference League"}
_EPS = 1e-12


def walk_forward_cups(histories: dict[str, pd.DataFrame], cups: pd.DataFrame, test_start,
                      refit_days: int = 28, train_years: float = 3.0, cup_comps: list[str] | None = None,
                      post_fit=None, **model_kw) -> pd.DataFrame:
    """Una fila por partido de copa con las probabilidades que habría dado el modelo.

    `cup_comps`: qué competiciones se prueban (por defecto las tres europeas; para
    copas nacionales, sus códigos). `post_fit`: función que retoca el modelo recién
    ajustado (las copas nacionales aplican el tope de la liga "OTRA").
    """
    matches, tl, _ = build_dataset(histories, cups)
    is_cup = matches["comp"].isin(cup_comps or list(CUP_NAME))
    test_start = pd.Timestamp(test_start)
    test = matches[is_cup & (matches["date"] >= test_start)]
    if test.empty:
        return pd.DataFrame()
    rows = []
    for w0 in pd.date_range(test_start, test["date"].max() + pd.Timedelta(days=1), freq=f"{refit_days}D"):
        t = test[(test["date"] >= w0) & (test["date"] < w0 + pd.Timedelta(days=refit_days))]
        if t.empty:
            continue
        train = matches[(matches["date"] < w0) & (matches["date"] >= w0 - pd.Timedelta(days=int(365 * train_years)))]
        try:
            m = DixonColes(**model_kw).fit(train, as_of=w0, team_league=tl)
        except ValueError:
            continue
        if post_fit is not None:
            m = post_fit(m)
        for _, r in t.iterrows():
            p = markets_from_matrix(m.score_matrix(r["home"], r["away"]))
            lam, mu = m.expected_goals(r["home"], r["away"])
            rows.append({
                "date": r["date"], "cup": r["comp"], "home": r["home"], "away": r["away"],
                "hg": r["hg"], "ag": r["ag"], "xg_home": lam, "xg_away": mu,
                "p_1": p["1"], "p_X": p["X"], "p_2": p["2"], "p_over25": p["Over 2.5"],
                "conocidos": int(r["home"] in tl) + int(r["away"] in tl),
            })
    return pd.DataFrame(rows)


def _result(df: pd.DataFrame) -> np.ndarray:
    return np.select([df["hg"] > df["ag"], df["hg"] == df["ag"]], ["1", "X"], "2")


def report(preds: pd.DataFrame, cup: str, prior: pd.DataFrame | None = None) -> dict:
    """Métricas de una copa. `prior`: partidos anteriores para la frecuencia base."""
    d = preds[preds["cup"] == cup]
    if d.empty:
        return {}
    res = _result(d)
    p_res = np.choose(pd.Series(res).map({"1": 0, "X": 1, "2": 2}).to_numpy(), [d["p_1"], d["p_X"], d["p_2"]])
    # Frecuencia base: la de los partidos de copa ANTERIORES al test (si hay), si no la del propio test
    ref = prior[prior["comp"] == cup] if prior is not None and not prior.empty else d
    if len(ref) < 50:  # copa sin temporadas previas suficientes: se usa la del propio periodo
        ref = d
    ref_res = pd.Series(_result(ref)).value_counts(normalize=True)
    base = pd.Series(res).map(ref_res).fillna(1 / 3).to_numpy()
    over = (d["hg"] + d["ag"]) > 2.5
    ref_over = float(((ref["hg"] + ref["ag"]) > 2.5).mean())
    fav = np.array(["1", "X", "2"])[d[["p_1", "p_X", "p_2"]].to_numpy().argmax(axis=1)]
    pmax = d[["p_1", "p_X", "p_2"]].max(axis=1).to_numpy()

    def ll(p):
        return float(-np.mean(np.log(np.clip(p, _EPS, 1))))

    by_cov = []
    for k, label in ((2, "ambos de ligas con datos"), (1, "uno de liga sin datos"), (0, "ninguno con datos")):
        mask = (d["conocidos"] == k).to_numpy()
        if mask.sum() >= 10:
            by_cov.append({"tipo": label, "partidos": int(mask.sum()), "ll_modelo": ll(p_res[mask]),
                           "ll_base": ll(base[mask]), "acierto_favorito": float((fav[mask] == res[mask]).mean())})

    bins = pd.cut(pmax, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    calib = (pd.DataFrame({"bin": bins, "pred": pmax, "real": fav == res})
             .groupby("bin", observed=True).agg(predicho=("pred", "mean"), real=("real", "mean"), n=("real", "size"))
             .reset_index())
    calib["bin"] = calib["bin"].astype(str)
    return {
        "partidos": int(len(d)),
        "desde": str(d["date"].min().date()), "hasta": str(d["date"].max().date()),
        "ll_modelo": ll(p_res), "ll_base": ll(base),
        "acierto_favorito": float((fav == res).mean()),
        "ll_over_modelo": ll(np.where(over, d["p_over25"], 1 - d["p_over25"])),
        "ll_over_base": ll(np.where(over, ref_over, 1 - ref_over)),
        "over_predicho": float(d["p_over25"].mean()), "over_real": float(over.mean()),
        "con_datos": float((d["conocidos"] == 2).mean()),
        "por_cobertura": pd.DataFrame(by_cov), "calibracion": calib,
    }
