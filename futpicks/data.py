"""Descarga y normalización de datos.

Todo lo que entra a la app pasa por aquí y sale con el MISMO esquema de columnas,
venga de donde venga. Así el modelo y la interfaz no tienen que saber si el dato
salió de football-data.co.uk, de API-Football o de otro dataset.

Esquema normalizado (un partido por fila):
    league, season, date, home, away, hg, ag,
    odds_h, odds_d, odds_a,            # cuota media del mercado antes del partido
    odds_over25, odds_under25,
    close_h, close_d, close_a,         # cuota media de cierre (justo antes del pitazo)
    close_over25, close_under25,
    hc, ac, hy, ay, hr, ar             # córners, amarillas y rojas de cada equipo
hg/ag (goles) son NaN en partidos que aún no se juegan (fixtures).
"""

from __future__ import annotations

import io
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from .config import DATA_DIR, DEFAULT_SEASONS_BACK, FD_BASE, LEAGUES, RAW_DIR

NORMALIZED_COLUMNS = [
    "league", "season", "date", "home", "away", "hg", "ag",
    "odds_h", "odds_d", "odds_a", "odds_over25", "odds_under25",
    "close_h", "close_d", "close_a", "close_over25", "close_under25",
    "hc", "ac", "hy", "ay", "hr", "ar",  # córners, amarillas y rojas (solo ligas principales)
    "hthg", "htag",                      # goles al medio tiempo
    "hsh", "ash", "hst", "ast",          # remates y remates a puerta (solo ligas principales)
    "hf", "af",                          # faltas cometidas
]

# Para cada columna normalizada, posibles nombres en los CSV de football-data,
# en orden de preferencia. Se usa la primera que exista y tenga datos.
# (football-data ha cambiado nombres con los años: BbAvH -> AvgH, etc.)
_CANDIDATES = {
    "home": ["HomeTeam", "Home"],
    "away": ["AwayTeam", "Away"],
    "hg": ["FTHG", "HG"],
    "ag": ["FTAG", "AG"],
    "odds_h": ["AvgH", "BbAvH", "PSH", "PH", "B365H"],
    "odds_d": ["AvgD", "BbAvD", "PSD", "PD", "B365D"],
    "odds_a": ["AvgA", "BbAvA", "PSA", "PA", "B365A"],
    "odds_over25": ["Avg>2.5", "BbAv>2.5", "P>2.5", "B365>2.5"],
    "odds_under25": ["Avg<2.5", "BbAv<2.5", "P<2.5", "B365<2.5"],
    "close_h": ["AvgCH", "PSCH", "B365CH"],
    "close_d": ["AvgCD", "PSCD", "B365CD"],
    "close_a": ["AvgCA", "PSCA", "B365CA"],
    "close_over25": ["AvgC>2.5", "PC>2.5", "B365C>2.5"],
    "close_under25": ["AvgC<2.5", "PC<2.5", "B365C<2.5"],
    "hc": ["HC"], "ac": ["AC"],
    "hy": ["HY"], "ay": ["AY"],
    "hr": ["HR"], "ar": ["AR"],
    "hthg": ["HTHG"], "htag": ["HTAG"],
    "hsh": ["HS"], "ash": ["AS"], "hst": ["HST"], "ast": ["AST"],
    "hf": ["HF"], "af": ["AF"],
}

CACHE_HOURS = 6  # cuánto tiempo se reutiliza un CSV descargado antes de volver a bajarlo


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #

def season_code(start_year: int) -> str:
    """2026 -> '2627' (formato de las URLs de football-data)."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start(today: date | None = None) -> int:
    """Las ligas europeas arrancan en julio/agosto: antes de julio seguimos en la temporada anterior."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def _download(url: str, cache_name: str, max_age_hours: float = CACHE_HOURS) -> bytes:
    """Descarga con caché en disco: si el archivo es reciente, no vuelve a pedirlo.

    Esto importa por dos razones: la app se recarga muchas veces mientras la usas,
    y football-data es un sitio gratuito al que no conviene martillar.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = RAW_DIR / cache_name
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_hours * 3600:
        return path.read_bytes()
    try:
        resp = requests.get(url, timeout=30, headers={"User-Agent": "fut-picks/0.1"})
        resp.raise_for_status()
    except requests.RequestException:
        if path.exists():  # sin internet: mejor datos viejos que nada
            return path.read_bytes()
        raise
    path.write_bytes(resp.content)
    return resp.content


def forget_downloads(history: bool = False, odds_min_age_hours: float = 1.0,
                     now: float | None = None) -> int:
    """Borra del caché en disco lo que cambia seguido para que se vuelva a descargar.

    Lo usa el botón "Actualizar" de la app. Siempre borra el calendario
    (cal_*.json) y las hojas de próximos partidos de football-data
    (fixtures_*.csv). Con history=True también borra los CSV de la temporada en
    curso (resultados), el Fantasy y los CSV "extra" (todas las temporadas en un
    archivo). Las temporadas cerradas no se tocan: no cambian y son las más pesadas.

    Las cuotas de The Odds API (data/api/odds_*.json) solo se borran si tienen
    más de `odds_min_age_hours`: cada consulta gasta créditos del plan gratis
    y apretar el botón varias veces seguidas no debe vaciarlo.

    Devuelve cuántos archivos borró.
    """
    now = time.time() if now is None else now
    patterns = ["cal_*.json", "fixtures_*.csv"]
    if history:
        sc = season_code(current_season_start())
        patterns += [f"*_{sc}.csv", "*_all.csv", "fpl_bootstrap.json"]
    targets = {p for pat in patterns for p in RAW_DIR.glob(pat)} if RAW_DIR.exists() else set()
    api_dir = DATA_DIR / "api"
    if api_dir.exists():
        targets |= {p for p in api_dir.glob("odds_*.json")
                    if p.name != "odds_api_credits.json" and now - p.stat().st_mtime >= odds_min_age_hours * 3600}
    n = 0
    for p in targets:
        try:
            p.unlink()
            n += 1
        except OSError:
            pass  # p. ej. abierto en otro programa en Windows
    return n


def _read_csv(raw: bytes) -> pd.DataFrame:
    # football-data a veces trae BOM, líneas vacías al final o encoding latin-1.
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo leer el CSV")


def _pick(df: pd.DataFrame, candidates: list[str]) -> pd.Series:
    """Devuelve la primera columna candidata que exista; si ninguna, una columna de NaN.

    Si una candidata existe pero está vacía en algunas filas, se rellena con la siguiente.
    """
    out = pd.Series(np.nan, index=df.index, dtype="object")
    for col in candidates:
        if col in df.columns:
            out = out.where(out.notna(), df[col])
    return out


def _parse_dates(s: pd.Series) -> pd.Series:
    # football-data usa dd/mm/yy en temporadas viejas y dd/mm/yyyy en las nuevas.
    return pd.to_datetime(s, dayfirst=True, errors="coerce", format="mixed")


def _kickoff_utc(df: pd.DataFrame) -> pd.Series:
    """Fecha + hora del partido en UTC (sin zona, para simplificar las comparaciones).

    football-data publica la hora en horario del Reino Unido. Si no hay hora,
    queda la fecha a medianoche.
    """
    dt = _parse_dates(df["Date"])
    if "Time" not in df.columns:
        return dt
    t = pd.to_timedelta(df["Time"].astype(str).str.strip().str.slice(0, 5) + ":00", errors="coerce")
    has_time = t.notna()
    local = (dt + t.fillna(pd.Timedelta(0)))
    utc = (local.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="shift_forward")
           .dt.tz_convert("UTC").dt.tz_localize(None))
    return utc.where(has_time & utc.notna(), dt)


def normalize_fd(df: pd.DataFrame, league: str, season: str | None = None) -> pd.DataFrame:
    """Convierte un CSV crudo de football-data al esquema normalizado."""
    df = df.dropna(how="all")
    out = pd.DataFrame(index=df.index)
    out["league"] = league
    if season is not None:
        out["season"] = season
    elif "Season" in df.columns:
        out["season"] = df["Season"].astype(str)
    else:
        out["season"] = None
    out["date"] = _kickoff_utc(df)
    for col, cands in _CANDIDATES.items():
        out[col] = _pick(df, cands)
    numeric = [c for c in NORMALIZED_COLUMNS if c not in ("league", "season", "date", "home", "away")]
    out[numeric] = out[numeric].apply(pd.to_numeric, errors="coerce")
    out = out.dropna(subset=["date", "home", "away"])
    out["home"] = out["home"].astype(str).str.strip()
    out["away"] = out["away"].astype(str).str.strip()
    return out[NORMALIZED_COLUMNS].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Fuentes
# --------------------------------------------------------------------------- #

def load_fd_main(code: str, seasons_back: int = DEFAULT_SEASONS_BACK, today: date | None = None) -> pd.DataFrame:
    """Ligas principales: un CSV por temporada en /mmz4281/<temporada>/<código>.csv."""
    start = current_season_start(today)
    frames = []
    for y in range(start - seasons_back, start + 1):
        sc = season_code(y)
        url = f"{FD_BASE}/mmz4281/{sc}/{code}.csv"
        # Las temporadas cerradas no cambian: se cachean "para siempre".
        max_age = CACHE_HOURS if y == start else 24 * 365
        try:
            raw = _download(url, f"{code}_{sc}.csv", max_age_hours=max_age)
        except requests.HTTPError:
            continue  # p. ej. la temporada nueva todavía no existe
        frames.append(normalize_fd(_read_csv(raw), code, sc))
    if not frames:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def load_fd_extra(code: str, seasons_back: int = DEFAULT_SEASONS_BACK, today: date | None = None) -> pd.DataFrame:
    """Ligas extra (MEX, USA...): un solo CSV con todas las temporadas en /new/<código>.csv."""
    fname = LEAGUES[code].fd_file if code in LEAGUES and LEAGUES[code].fd_file else code
    raw = _download(f"{FD_BASE}/new/{fname}.csv", f"{code}_all.csv")
    df = normalize_fd(_read_csv(raw), code)
    # Aquí las temporadas tienen formatos distintos ("2025/2026", "2026"),
    # así que se filtra por fecha, que es más simple y robusto.
    today = pd.Timestamp(today or date.today())
    cutoff = today - pd.Timedelta(days=365 * (seasons_back + 1))
    return df[df["date"] >= cutoff].reset_index(drop=True)


def load_fixtures(today: date | None = None) -> pd.DataFrame:
    """Próximos partidos con cuotas, de las dos hojas de fixtures de football-data.

    football-data actualiza estos archivos normalmente los martes/miércoles y
    viernes con los partidos de los próximos días.
    """
    frames = []
    for name, url in [
        ("fixtures_main.csv", f"{FD_BASE}/fixtures.csv"),
        ("fixtures_extra.csv", f"{FD_BASE}/new_league_fixtures.csv"),
    ]:
        try:
            df = _read_csv(_download(url, name, max_age_hours=3))
        except (requests.RequestException, ValueError):
            continue
        if df.empty:
            continue
        if "Div" in df.columns:
            league = df["Div"].astype(str)
        elif "Country" in df.columns:
            league = df["Country"].map(_EXTRA_COUNTRY_TO_CODE)
        else:
            continue
        for lg in league.dropna().unique():
            if lg in LEAGUES:
                frames.append(normalize_fd(df[league == lg], lg))
    if not frames:
        return pd.DataFrame(columns=NORMALIZED_COLUMNS)
    fx = pd.concat(frames, ignore_index=True)
    fx = fx[fx["hg"].isna()]  # solo partidos sin jugar
    today_ts = pd.Timestamp(today or date.today())
    return fx[fx["date"] >= today_ts - pd.Timedelta(days=1)].sort_values("date").reset_index(drop=True)


_EXTRA_COUNTRY_TO_CODE = {
    "Mexico": "MEX", "USA": "USA", "Austria": "AUT", "Switzerland": "SUI",
    "Denmark": "DEN", "Norway": "NOR", "Sweden": "SWE",
    "Poland": "POL", "Romania": "ROU", "Ireland": "IRL", "Finland": "FIN",
}


def load_league(code: str, seasons_back: int = DEFAULT_SEASONS_BACK, today: date | None = None) -> pd.DataFrame:
    """Punto de entrada único: histórico de una liga, sea cual sea su fuente."""
    from .names import unify_spellings

    lg = LEAGUES[code]
    if lg.source == "fd_main":
        return unify_spellings(load_fd_main(code, seasons_back, today))
    if lg.source == "fd_extra":
        return unify_spellings(load_fd_extra(code, seasons_back, today))
    if lg.source == "dcup":
        raise ValueError("Las copas nacionales no tienen histórico propio: usa futpicks/domestic.py")
    if lg.source == "cups":
        raise ValueError("La Champions no tiene histórico propio: usa el modelo europeo (futpicks/europe.py)")
    if lg.source == "api":
        from .api_football import ApiFootball  # import tardío: solo si hay clave
        return ApiFootball.from_env().load_results(code, seasons_back, today)
    raise ValueError(f"Fuente desconocida: {lg.source}")


def played(df: pd.DataFrame) -> pd.DataFrame:
    return df.dropna(subset=["hg", "ag"]).sort_values("date").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Dataset alternativo para backtests largos u offline
# --------------------------------------------------------------------------- #

def load_club_football_dataset(path: str, divisions: list[str] | None = None) -> pd.DataFrame:
    """Lee el Matches.csv de github.com/xgabora/Club-Football-Match-Data-2000-2025.

    Son los mismos datos de football-data (25 temporadas, 38 ligas) ya unificados.
    Útil para backtests largos sin depender de internet. Ojo: solo trae cuotas
    de apertura (no de cierre), así que no sirve para medir CLV.
    """
    df = pd.read_csv(path, low_memory=False)
    if divisions:
        df = df[df["Division"].isin(divisions)]
    out = pd.DataFrame({
        "league": df["Division"],
        "season": None,
        "date": pd.to_datetime(df["MatchDate"], errors="coerce"),
        "home": df["HomeTeam"], "away": df["AwayTeam"],
        "hg": df["FTHome"], "ag": df["FTAway"],
        "odds_h": df["OddHome"], "odds_d": df["OddDraw"], "odds_a": df["OddAway"],
        "odds_over25": df["Over25"], "odds_under25": df["Under25"],
        "close_h": np.nan, "close_d": np.nan, "close_a": np.nan,
        "close_over25": np.nan, "close_under25": np.nan,
        "hc": df["HomeCorners"], "ac": df["AwayCorners"],
        "hy": df["HomeYellow"], "ay": df["AwayYellow"],
        "hr": df["HomeRed"], "ar": df["AwayRed"],
        "hthg": df["HTHome"], "htag": df["HTAway"],
        "hsh": df["HomeShots"], "ash": df["AwayShots"], "hst": df["HomeTarget"], "ast": df["AwayTarget"],
        "hf": df["HomeFouls"], "af": df["AwayFouls"],
    })
    return out.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

