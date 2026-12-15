"""Estadísticas por jugador y por partido desde la API pública de ESPN.

Por qué ESPN: es la única fuente gratis que encontramos (dic-2026) con
remates, remates a puerta, tarjetas y faltas de CADA jugador en CADA partido,
y que además cubre todas las competiciones de la app: Premier, Championship,
LaLiga, Serie A, Bundesliga, Ligue 1, Eredivisie, Portugal, Escocia, Turquía,
Bélgica, Grecia, Liga MX, MLS, Arabia, Champions, Europa y Conference League.
Understat está caído, FBref bloquea descargas automáticas y el Fantasy de la
Premier no publica remates.

Ojo: es una API no oficial (la misma que usa su web). No pide clave, pero
ESPN puede cambiarla o cortarla sin aviso. Por eso todo se guarda en disco:
un partido terminado no cambia, así que solo se descarga una vez.

Cómo se arma la información:

1. scoreboard?dates=AAAAMM  -> los partidos de un mes (se usan los terminados).
2. summary?event=ID          -> alineaciones con las estadísticas de cada
   jugador: titular o suplente, minuto en que entró o salió, remates, remates
   a puerta, amarillas, rojas y faltas.
3. Los minutos jugados se calculan con los minutos de los cambios: un titular
   que sale al 68' jugó 68; un suplente que entra al 82' jugó 8.

Con eso, `player_rates` calcula la tasa por 90 minutos de cada jugador,
encogida hacia la media de su posición (ver la explicación ahí).
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from .config import RAW_DIR
from .names import match_team

BASE = "https://site.web.api.espn.com/apis/site/v2/sports/soccer"
CACHE = RAW_DIR / "espn"
HEADERS = {"User-Agent": "Mozilla/5.0 (fut-picks; uso personal)", "Accept": "application/json"}

# Código de la app -> liga en ESPN
SLUGS = {
    "E0": "eng.1", "E1": "eng.2", "SP1": "esp.1", "I1": "ita.1", "D1": "ger.1", "F1": "fra.1",
    "N1": "ned.1", "P1": "por.1", "SC0": "sco.1", "T1": "tur.1", "B1": "bel.1", "G1": "gre.1",
    "MEX": "mex.1", "USA": "usa.1", "SAU": "ksa.1",
    "CL": "uefa.champions", "EL": "uefa.europa", "ECL": "uefa.europa.conf",
}

STATS = {"totalShots": "remates", "shotsOnTarget": "a_puerta", "yellowCards": "amarillas",
         "redCards": "rojas", "foulsCommitted": "faltas", "totalGoals": "goles"}
ROW_COLS = ["event", "date", "home_away", "team", "rival", "player_id", "jugador", "pos", "titular",
            "minutos", *STATS.values()]


# --------------------------------------------------------------------------- #
# Descarga con caché
# --------------------------------------------------------------------------- #
def _get(url: str, timeout: int = 20) -> dict:
    r = requests.get(url, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def month_events(slug: str, yyyymm: str, current: bool) -> list[dict]:
    """Partidos terminados de un mes: [{'id', 'date'}]. Meses cerrados se guardan para siempre."""
    path = CACHE / slug / f"month_{yyyymm}.json"
    if path.exists() and not current:
        return json.loads(path.read_text(encoding="utf-8"))
    data = _get(f"{BASE}/{slug}/scoreboard?dates={yyyymm}&limit=500")
    evs = [{"id": e["id"], "date": e["date"]} for e in data.get("events", [])
           if e.get("status", {}).get("type", {}).get("completed")]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evs), encoding="utf-8")
    return evs


def _minute(txt: str) -> int | None:
    m = re.match(r"(\d+)'", txt or "")
    return min(90, int(m.group(1))) if m else None


def parse_summary(summary: dict) -> list[dict]:
    """Una fila por jugador que jugó (titular o entró de cambio)."""
    comp = summary["header"]["competitions"][0]
    date = comp["date"]
    names = {c["homeAway"]: c["team"]["displayName"] for c in comp["competitors"]}
    rows = []
    for team in summary.get("rosters", []):
        side = team["homeAway"]
        rival = names.get("away" if side == "home" else "home")
        for p in team.get("roster", []):
            st = {s["name"]: s.get("value") or 0 for s in p.get("stats", [])}
            if not st.get("appearances"):
                continue  # en la banca sin entrar
            subs = [_minute(x.get("clock", {}).get("displayValue")) for x in p.get("plays", []) if x.get("substitution")]
            subs = [s for s in subs if s is not None]
            if p.get("starter"):
                minutes = subs[0] if p.get("subbedOut") and subs else 90
            else:
                came = subs[0] if subs else 75
                left = subs[1] if p.get("subbedOut") and len(subs) > 1 else 90
                minutes = max(1, left - came)
            rows.append({
                "event": summary["header"]["id"], "date": date[:10], "home_away": side,
                "team": team["team"]["displayName"], "rival": rival,
                "player_id": p["athlete"]["id"], "jugador": p["athlete"]["displayName"],
                "pos": (p.get("position") or {}).get("abbreviation"), "titular": bool(p.get("starter")),
                "minutos": minutes, **{v: float(st.get(k, 0)) for k, v in STATS.items()},
            })
    return rows


def event_rows(slug: str, event_id: str) -> list[dict]:
    path = CACHE / slug / "events" / f"{event_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = parse_summary(_get(f"{BASE}/{slug}/summary?event={event_id}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def cached_events(slug: str) -> int:
    d = CACHE / slug / "events"
    return len(list(d.glob("*.json"))) if d.exists() else 0


def load_player_log(code: str, days: int = 365, today: pd.Timestamp | None = None, progress=None) -> pd.DataFrame:
    """Todas las apariciones de jugadores de una competición en los últimos `days` días."""
    slug = SLUGS[code]
    today = pd.Timestamp(today or pd.Timestamp.now()).normalize()
    months = pd.period_range(today - pd.Timedelta(days=days), today, freq="M")
    events = []
    for m in months:
        try:
            events += month_events(slug, m.strftime("%Y%m"), current=(m == months[-1] or m == months[-2]))
        except requests.RequestException:
            continue
    ids = sorted({e["id"] for e in events})
    rows, done = [], 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for r in pool.map(lambda i: _safe_rows(slug, i), ids):
            rows += r
            done += 1
            if progress and done % 10 == 0:
                progress(done / max(len(ids), 1))
    df = pd.DataFrame(rows, columns=ROW_COLS)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _safe_rows(slug: str, event_id: str) -> list[dict]:
    try:
        return event_rows(slug, event_id)
    except (requests.RequestException, KeyError, ValueError):
        return []


# --------------------------------------------------------------------------- #
# Modelo por jugador
# --------------------------------------------------------------------------- #
def pos_group(abbr: str | None) -> str | None:
    """G (portero), D, M o F a partir de la posición de ESPN ('CD-L', 'LM', 'F'...)."""
    if not abbr or abbr == "SUB":
        return None
    if abbr == "G":
        return "G"
    if re.match(r"^(CD|CB|LB|RB|D|LWB|RWB)", abbr):
        return "D"
    if re.match(r"^(F|CF|ST|LF|RF|S)", abbr):
        return "F"
    return "M"


# Cuánto se encoge cada estadística hacia la media de la posición, en "partidos
# completos de peso" (K). Elegido con un backtest (ver PROPS_BACKTEST abajo):
# remates tienen mucha señal individual (K bajo); tarjetas casi nada (K alto).
SHRINK = {"remates": 3.0, "a_puerta": 6.0, "tarjetas": 20.0, "faltas": 6.0}
# Dispersión de la binomial negativa (más varianza que un Poisson). 0 = Poisson.
DISPERSION = {"remates": 0.3, "a_puerta": 0.3, "tarjetas": 0.0, "faltas": 0.3}

# Backtest (dic-2026, ESPN): entrenado con partidos hasta el 20-oct-2026 y probado en
# los titulares (sin porteros) de después. Log-loss, menor es mejor:
#                         jugador  media de su posición
#   Liga MX  remates 1+    0.603     0.643     (1,200 casos)
#   Liga MX  a puerta 1+   0.533     0.562
#   Liga MX  tarjeta       0.466     0.470
#   Premier  remates 1+    0.589     0.608     (1,400 casos)
#   Premier  a puerta 1+   0.540     0.555
#   Premier  tarjeta       0.457     0.458
# Calibración: remates 1+ predicho 60% / real 58% (MX) y 59% / 61% (EPL).
PROPS_BACKTEST = True


def player_rates(log: pd.DataFrame, as_of: pd.Timestamp | None = None, active_days: int = 75) -> pd.DataFrame:
    """Tasa por 90 minutos de cada jugador, encogida hacia la media de su posición.

    tasa = (lo que hizo + media_posición x K) / (minutos/90 + K)

    Con pocos minutos manda la media de su posición; con muchos, su propio
    historial. Solo se dejan jugadores que jugaron en los últimos
    `active_days` días (los que se fueron del equipo desaparecen).
    """
    if log.empty:
        return pd.DataFrame()
    df = log.copy()
    if as_of is not None:
        df = df[df["date"] < pd.Timestamp(as_of)]
    df["tarjetas"] = df["amarillas"] + df["rojas"]
    df["grupo"] = df["pos"].map(pos_group)
    grp = (df.dropna(subset=["grupo"]).groupby("player_id")["grupo"]
           .agg(lambda s: s.value_counts().index[0]))
    df["grupo"] = df["player_id"].map(grp).fillna("M")

    stats = list(SHRINK)
    pos = df.groupby("grupo")[stats + ["minutos"]].sum()
    pos_rate = pos[stats].div(pos["minutos"], axis=0) * 90

    last = df.sort_values("date").groupby("player_id").tail(1).set_index("player_id")
    g = df.groupby("player_id")
    out = pd.DataFrame({
        "jugador": last["jugador"], "equipo": last["team"], "grupo": last["grupo"],
        "ultimo": last["date"], "partidos": g.size(), "titular": g["titular"].sum(),
        "minutos": g["minutos"].sum(),
    })
    starts = df[df["titular"]].groupby("player_id")["minutos"].mean()
    out["min_titular"] = starts.reindex(out.index).fillna(80.0)
    for s in stats:
        prior = out["grupo"].map(pos_rate[s]).fillna(pos_rate[s].mean())
        out[f"{s}_90"] = (g[s].sum() + prior * SHRINK[s]) / (out["minutos"] / 90 + SHRINK[s])
        out[f"{s}_total"] = g[s].sum()
    ref = pd.Timestamp(as_of) if as_of is not None else df["date"].max()
    out = out[out["ultimo"] >= ref - pd.Timedelta(days=active_days)]
    return out.reset_index()


def _at_least(mean: np.ndarray, k: int, alpha: float) -> np.ndarray:
    from scipy.stats import nbinom, poisson

    mean = np.asarray(mean, float)
    if alpha < 1e-6:
        return 1 - poisson.cdf(k - 1, mean)
    r = 1 / alpha
    return 1 - nbinom.cdf(k - 1, r, r / (r + mean))


def match_props(rates: pd.DataFrame, team: str, top: int = 20) -> pd.DataFrame:
    """Props de los jugadores de `team` para su próximo partido.

    Media esperada = tasa por 90 x minutos esperados (los de titular si suele
    serlo; si suele entrar de cambio, sus minutos medios).
    No se ajusta por rival ni por árbitro (ver limitaciones en la explicación).
    """
    p = rates[(rates["equipo"] == team) & (rates["grupo"] != "G")].copy()
    if p.empty:
        return p
    p["titular_pct"] = p["titular"] / p["partidos"]
    # Si suele ser titular, sus minutos de titular; si suele entrar de cambio, sus minutos medios
    # (así un suplente no aparece con 80 minutos que no va a jugar).
    exp_min = np.where(p["titular_pct"] >= 0.5, p["min_titular"], p["minutos"] / p["partidos"])
    p["min_esp"] = exp_min
    f = exp_min / 90
    for s in SHRINK:
        p[f"{s}_esp"] = p[f"{s}_90"] * f
    a = DISPERSION
    p["Remates 1+"] = _at_least(p["remates_esp"], 1, a["remates"])
    p["Remates 2+"] = _at_least(p["remates_esp"], 2, a["remates"])
    p["Remates 3+"] = _at_least(p["remates_esp"], 3, a["remates"])
    p["A puerta 1+"] = _at_least(p["a_puerta_esp"], 1, a["a_puerta"])
    p["A puerta 2+"] = _at_least(p["a_puerta_esp"], 2, a["a_puerta"])
    p["Tarjeta"] = _at_least(p["tarjetas_esp"], 1, a["tarjetas"])
    p["Faltas 2+"] = _at_least(p["faltas_esp"], 2, a["faltas"])
    return p.sort_values("remates_esp", ascending=False).head(top).reset_index(drop=True)


def espn_team(name: str, rates: pd.DataFrame) -> str | None:
    """Traduce el nombre del equipo en la app al nombre que usa ESPN."""
    teams = sorted(rates["equipo"].unique()) if not rates.empty else []
    if name in teams:
        return name
    return match_team(name, teams)
