"""Automejora: ajuste automático de parámetros por competición.

El problema que resuelve: un mismo modelo con los mismos parámetros no es igual
de bueno en todas las ligas. La Liga MX cambia de plantillas cada torneo y
conviene "olvidar" rápido los partidos viejos (xi alto); la Premier es más
estable y aguanta más memoria. Y lo más importante: cuánto confiar en el modelo
frente a la cuota del mercado (w_model) depende de la liga. En ligas muy
líquidas el mercado es casi imbatible y w_model debería ser bajo.

Cómo funciona, paso a paso:

1. Toma el último año de partidos jugados de la liga (con cuotas).
2. Para cada combinación de la rejilla (xi, ridge) corre un walk-forward:
   reajusta el modelo cada 14 días usando SOLO partidos anteriores y predice
   los siguientes. Es exactamente lo que habría pasado en vivo.
3. Elige la combinación con menor log-loss del modelo en 1X2.
4. Con las predicciones de esa combinación busca el peso w_model que minimiza
   el log-loss de la mezcla modelo/mercado (1X2 y Over/Under 2.5).
5. Guarda todo en data/tuning.json con la fecha, para no repetirlo en cada
   arranque. Se vuelve a ajustar solo cuando el ajuste "caduca": han pasado
   más de 7 días o hay al menos 10 partidos nuevos jugados desde entonces.

Ese último punto es la "automejora": cada semana, con los resultados nuevos,
los parámetros se recalculan solos. No es magia (no aprende nada que no esté en
los datos), pero evita usar parámetros que eran buenos hace meses.

También se puede correr a mano para todas las ligas:

    python -m futpicks.tuning            # solo las caducadas
    python -m futpicks.tuning --force    # todas
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .backtest import walk_forward
from .config import DATA_DIR, DEFAULT_XI, LEAGUES

TUNING_FILE = DATA_DIR / "tuning.json"

# Rejilla de búsqueda. Pequeña a propósito: cada punto es un walk-forward
# completo, y con un año de datos las diferencias finas son ruido.
XI_GRID = (0.0010, 0.0019, 0.0030)
RIDGE_GRID = (1.5, 3.0, 6.0)
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)

DEFAULT_W = 0.3
MIN_MATCHES = 120          # con menos partidos de prueba no nos fiamos del ajuste
MAX_AGE_DAYS = 7
NEW_MATCHES_TRIGGER = 10


@dataclass
class Tuned:
    code: str
    xi: float = DEFAULT_XI
    ridge: float = 3.0
    w_model: float = DEFAULT_W
    logloss_model: float | None = None
    logloss_market: float | None = None
    logloss_blend: float | None = None
    logloss_default: float | None = None   # modelo con parámetros de fábrica, para comparar
    n_matches: int = 0
    data_until: str | None = None          # último partido usado (para saber cuándo hay nuevos)
    tuned_at: str | None = None
    status: str = "default"                # "tuned" | "default" (pocos datos o sin cuotas)

    @property
    def gain_vs_market(self) -> float | None:
        """Positivo = la mezcla pronostica mejor que el mercado solo (en log-loss)."""
        if self.logloss_market is None or self.logloss_blend is None:
            return None
        return self.logloss_market - self.logloss_blend


# --------------------------------------------------------------------------- #
# Persistencia
# --------------------------------------------------------------------------- #
def load_all() -> dict[str, Tuned]:
    if not TUNING_FILE.exists():
        return {}
    try:
        raw = json.loads(TUNING_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    fields = set(Tuned.__dataclass_fields__)
    return {c: Tuned(**{k: v for k, v in d.items() if k in fields}) for c, d in raw.items()}


def save(t: Tuned) -> None:
    allp = load_all()
    allp[t.code] = t
    TUNING_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = TUNING_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({c: asdict(v) for c, v in allp.items()}, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(TUNING_FILE)  # escritura atómica: nunca queda un JSON a medias


def params_for(code: str) -> Tuned:
    """Parámetros a usar para una liga: los ajustados si existen, si no los de fábrica."""
    return load_all().get(code, Tuned(code))


def is_stale(t: Tuned | None, history: pd.DataFrame, now: pd.Timestamp | None = None) -> bool:
    """¿Toca reajustar? Sí si nunca se ajustó, si es viejo o si hay partidos nuevos."""
    if t is None or t.tuned_at is None:
        return True
    now = now or pd.Timestamp.now()
    if now - pd.Timestamp(t.tuned_at) > pd.Timedelta(days=MAX_AGE_DAYS):
        return True
    if t.data_until is not None and not history.empty:
        new = (history["date"] > pd.Timestamp(t.data_until)).sum()
        if new >= NEW_MATCHES_TRIGGER:
            return True
    return False


def tunable(code: str) -> bool:
    """Las copas usan el modelo europeo (tienen su propio backtest) y Arabia no tiene modelo."""
    return LEAGUES[code].source in ("fd_main", "fd_extra")


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
_EPS = 1e-12


def _logloss(preds: pd.DataFrame, col: str, markets=("1", "X", "2")) -> float:
    x = preds[preds["known"] & preds["market"].isin(markets) & preds["won"]]
    if x.empty:
        return float("nan")
    return float(-np.mean(np.log(np.clip(x[col], _EPS, 1))))


def best_weight(preds: pd.DataFrame) -> tuple[float, float]:
    """w_model que minimiza el log-loss de la mezcla en 1X2 + Over/Under 2.5."""
    x = preds[preds["known"] & preds["won"]]
    best_w, best_ll = DEFAULT_W, float("inf")
    for w in W_GRID:
        p = w * x["p_model"] + (1 - w) * x["p_market"]
        # Los dos mercados pesan igual: se promedian sus log-loss
        ll = np.mean([
            -np.mean(np.log(np.clip(p[x["market"].isin(m)], _EPS, 1)))
            for m in (("1", "X", "2"), ("Over 2.5", "Under 2.5")) if x["market"].isin(m).any()
        ])
        if ll < best_ll - 1e-6:
            best_w, best_ll = float(w), float(ll)
    return best_w, best_ll


# --------------------------------------------------------------------------- #
# Ajuste
# --------------------------------------------------------------------------- #
def tune_league(code: str, history: pd.DataFrame, test_days: int = 365, refit_days: int = 14,
                progress=None) -> Tuned:
    """Busca los mejores (xi, ridge, w_model) para una liga con un walk-forward."""
    hist = history.dropna(subset=["hg", "ag"]).sort_values("date")
    now = pd.Timestamp.now().floor("s").isoformat()
    out = Tuned(code, tuned_at=now, data_until=str(hist["date"].max()) if not hist.empty else None)
    if hist.empty:
        return out
    test_start = hist["date"].max() - pd.Timedelta(days=test_days)

    grid = [(xi, r) for xi in XI_GRID for r in RIDGE_GRID]
    results = {}
    for k, (xi, ridge) in enumerate(grid):
        preds = walk_forward(hist, test_start, refit_days=refit_days, xi=xi, model_kw={"ridge": ridge})
        if preds.empty:
            return out  # sin cuotas en el periodo: no hay contra qué comparar
        results[(xi, ridge)] = preds
        if progress:
            progress((k + 1) / len(grid))

    scores = {k: _logloss(p, "p_model") for k, p in results.items()}
    (xi, ridge), ll = min(scores.items(), key=lambda kv: kv[1])
    preds = results[(xi, ridge)]
    n = int(preds.loc[preds["market"] == "1", ["date", "home"]].drop_duplicates().shape[0])
    out.n_matches = n
    out.logloss_model = ll
    out.logloss_market = _logloss(preds, "p_market")
    out.logloss_default = scores.get((DEFAULT_XI, 3.0))
    if n < MIN_MATCHES:
        return out  # se registra la evaluación pero se quedan los parámetros de fábrica

    w, _ = best_weight(preds)
    out.xi, out.ridge, out.w_model, out.status = float(xi), float(ridge), w, "tuned"
    blend = preds.assign(p_model=w * preds["p_model"] + (1 - w) * preds["p_market"])
    out.logloss_blend = _logloss(blend, "p_model")
    return out


def tune_stale(histories: dict[str, pd.DataFrame], force: bool = False, progress=None) -> list[Tuned]:
    """Reajusta las ligas caducadas. `histories`: {código: partidos jugados}."""
    current = load_all()
    done = []
    todo = [c for c in histories if tunable(c) and (force or is_stale(current.get(c), histories[c]))]
    for i, c in enumerate(todo):
        if progress:
            progress(i / max(len(todo), 1), LEAGUES[c].name)
        t = tune_league(c, histories[c])
        save(t)
        done.append(t)
    if progress and todo:
        progress(1.0, "")
    return done


def summary_table(codes: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for c, t in load_all().items():
        if codes is not None and c not in codes:
            continue
        rows.append({
            "liga": LEAGUES[c].name if c in LEAGUES else c, "code": c, "estado": t.status,
            "xi": t.xi, "ridge": t.ridge, "w_model": t.w_model, "partidos": t.n_matches,
            "ll_modelo": t.logloss_model, "ll_fabrica": t.logloss_default,
            "ll_mercado": t.logloss_market, "ll_mezcla": t.logloss_blend,
            "ajustado": t.tuned_at,
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":  # pragma: no cover - uso por línea de comandos
    import sys

    from .data import load_league, played

    force = "--force" in sys.argv
    hs = {}
    for c in LEAGUES:
        if not tunable(c):
            continue
        try:
            hs[c] = played(load_league(c))
        except Exception as e:  # noqa: BLE001
            print(f"{c}: sin datos ({e})")
    t0 = time.time()
    for t in tune_stale(hs, force=force, progress=lambda f, name: print(f"  {f:.0%} {name}")):
        print(f"{t.code}: {t.status} xi={t.xi} ridge={t.ridge} w={t.w_model} "
              f"ll modelo={t.logloss_model} mercado={t.logloss_market} mezcla={t.logloss_blend}")
    print(f"Listo en {time.time() - t0:.0f}s")
