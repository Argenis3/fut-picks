"""Fut picks: interfaz web (Streamlit).

Ejecuta con:  streamlit run app.py

Streamlit vuelve a correr este archivo completo de arriba a abajo cada vez que
tocas un control. Por eso todo lo caro (descargar datos, ajustar modelos,
backtests) va dentro de funciones con @st.cache_data / @st.cache_resource:
la primera vez se calcula y las siguientes se reutiliza.

Organización de la pantalla:
- Portada: barra superior con las secciones, tus ajustes y la competición que estás viendo
  ("Todas" o una en concreto). Todo lo demás se filtra por esa competición.
- Pestañas: Picks, Analizar partido, Ratings, Rendimiento (backtest, automejora
  y aciertos reales) y Cómo funciona.
"""

from __future__ import annotations

import hashlib
import math
import os
import re

import pandas as pd
import streamlit as st

from futpicks import api_football, cup_backtest, espn, odds_api, tracker, tuning
from futpicks.explain import explain_pick, recent_form
from futpicks.backtest import evaluate, walk_forward
from futpicks import domestic, schedule, ui, upcoming
from futpicks.config import CUP_CODES, DEFAULT_XI, DISPLAY_TZ, GROUPS, LEAGUES, group_of, is_cup
from futpicks.counts import CountModel, count_markets
from futpicks.data import current_season_start, forget_downloads, load_fixtures, load_league, played
from futpicks.europe import europe_codes, fit_europe, league_strength, map_cup_names
from futpicks.halftime import HalfSplit, halftime_markets
from futpicks.markets import group_markets, markets_from_matrix, top_scores
from futpicks.players import load_fpl_raw, player_props, players_table
from futpicks.model import DixonColes
from futpicks.picks import analyze_fixtures, filter_value, market_probs_from_row, moneyline_verdict
from futpicks.value import expected_value, fair_odds, kelly

st.set_page_config(page_title="Fut picks", page_icon=":material/sports_soccer:", layout="wide")


def _secrets_to_env() -> None:
    """Pasa las claves de st.secrets a variables de entorno.

    En tu PC las claves viven en .env; en Streamlit Community Cloud no hay .env
    (no se sube a GitHub) y se ponen en Settings > Secrets. Los módulos de
    futpicks leen os.environ, así que basta con copiarlas ahí. Lo que ya esté en
    el entorno gana, y si no hay archivo de secrets no pasa nada.
    """
    try:
        for k in ("ODDS_API_KEY", "API_FOOTBALL_KEY"):
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:  # noqa: BLE001 - sin secrets.toml st.secrets lanza error al leerlo
        pass


_secrets_to_env()

# Tema: los colores base están en .streamlit/config.toml y el resto en futpicks/ui.py y ui.css.
# st.context.theme dice si el navegador está en claro u oscuro.
st.html(ui.styles(st.context.theme.type))
match_list = ui.register_match_list()

HAS_API = api_football.has_key()


# --------------------------------------------------------------------------- #
# Capa de datos con caché
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=6 * 3600, show_spinner="Descargando histórico...")
def get_history(code: str) -> pd.DataFrame:
    return played(load_league(code))


@st.cache_resource(ttl=6 * 3600, show_spinner="Ajustando modelo europeo (todas las ligas + copas)...")
def get_europe_model(xi: float):
    """Modelo conjunto para las copas europeas. La primera vez descarga todas las ligas europeas."""
    histories = {}
    for c in europe_codes():
        try:
            histories[c] = get_history(c)
        except Exception:  # noqa: BLE001 - una liga caída no debe tumbar todo el modelo
            continue
    y = current_season_start()
    cups = schedule.cup_results([y - 2, y - 1, y])
    # ridge=12 y league_ridge=5: lo que mejor pronosticó en copas 2024-2026
    return fit_europe(histories, cups, ridge=12.0, league_ridge=5.0, xi=xi)


def _country_histories(country: str) -> dict[str, pd.DataFrame]:
    hs = {}
    for c in domestic.country_codes(country):
        try:
            hs[c] = get_history(c)
        except Exception:  # noqa: BLE001 - una división caída no debe tumbar el modelo del país
            continue
    return hs


@st.cache_resource(ttl=6 * 3600, show_spinner="Ajustando modelo del país (todas sus divisiones + copas)...")
def get_domestic_model(country: str, xi: float):
    """Modelo de un país para sus copas nacionales: (modelo, traducción de nombres de ESPN)."""
    y = current_season_start()
    cups = domestic.country_cup_results(country, [y - 2, y - 1, y])
    return domestic.fit_domestic(_country_histories(country), cups, xi=xi)


@st.cache_resource(ttl=6 * 3600, show_spinner="Ajustando modelo...")
def get_model(code: str, xi: float, ridge: float) -> DixonColes:
    # xi y ridge forman parte de la llave del caché: si la automejora los
    # cambia, el modelo se vuelve a ajustar solo.
    if LEAGUES[code].source == "cups":
        return get_europe_model(DEFAULT_XI)[0]
    if LEAGUES[code].source == "dcup":
        return get_domestic_model(LEAGUES[code].country, DEFAULT_XI)[0]
    return DixonColes(xi=xi, ridge=ridge).fit(get_history(code))


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def get_results(code: str) -> pd.DataFrame:
    """Partidos ya jugados con los MISMOS nombres que usan los próximos partidos.

    Sirve para cruzar las predicciones guardadas con lo que pasó de verdad.
    """
    src = LEAGUES[code].source
    if src in ("fd_main", "fd_extra"):
        return get_history(code)
    if src == "cups":
        y = current_season_start()
        cups = schedule.cup_results([y])
        cups = cups[cups["cup"] == LEAGUES[code].fixture_slug]
        tl = get_europe_model(DEFAULT_XI)[0].team_league
        mp = map_cup_names(list(cups["home"]) + list(cups["away"]), tl)
        return cups.assign(home=cups["home"].map(mp), away=cups["away"].map(mp))
    if src == "dcup":
        res = domestic.cup_results(code, [current_season_start()])
        tl = get_domestic_model(LEAGUES[code].country, DEFAULT_XI)[0].team_league
        mp = map_cup_names(list(res["home"]) + list(res["away"]), tl)
        return res.assign(home=res["home"].map(mp), away=res["away"].map(mp))
    return pd.DataFrame(columns=["date", "home", "away", "hg", "ag"])


@st.cache_resource(ttl=6 * 3600, show_spinner="Ajustando modelo de córners/tarjetas...")
def get_count_model(code: str, stat: str, xi: float) -> CountModel | None:
    """None si la liga no trae córners/tarjetas (Liga MX y MLS en football-data)."""
    if is_cup(code):
        return None
    try:
        return CountModel(stat=stat, xi=xi).fit(get_history(code))
    except Exception:  # noqa: BLE001 - liga sin esas columnas o sin datos
        return None


@st.cache_resource(ttl=6 * 3600)
def get_half_split(code: str, xi: float) -> HalfSplit:
    if LEAGUES[code].source not in ("fd_main", "fd_extra"):
        return HalfSplit()
    try:
        return HalfSplit.fit(get_history(code), xi)
    except Exception:  # noqa: BLE001
        return HalfSplit()


@st.cache_data(ttl=6 * 3600, show_spinner="Descargando jugadores (Fantasy Premier League)...")
def get_players() -> pd.DataFrame | None:
    """Jugadores de la Premier con nombres de equipo de football-data. None si no hay conexión."""
    try:
        h = get_history("E0")
        return players_table(load_fpl_raw(), sorted(set(h["home"]) | set(h["away"])))
    except Exception:  # noqa: BLE001
        return None


@st.cache_data(ttl=24 * 3600, show_spinner="Backtest de copas europeas (reajusta el modelo europeo cada 4 semanas, tarda 1-2 min)...")
def get_cup_backtest() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Walk-forward de las dos últimas temporadas de copas. Devuelve (predicciones, partidos previos)."""
    histories = {}
    for c in europe_codes():
        try:
            histories[c] = get_history(c)
        except Exception:  # noqa: BLE001
            continue
    y = current_season_start()
    cups = schedule.cup_results([y - 3, y - 2, y - 1, y])
    start = pd.Timestamp(year=y - 1, month=7, day=1)
    preds = cup_backtest.walk_forward_cups(histories, cups, start, ridge=12.0, league_ridge=5.0, xi=DEFAULT_XI)
    prior = cups[cups["date"] < start].rename(columns={"cup": "comp"})
    return preds, prior


@st.cache_data(ttl=24 * 3600, show_spinner="Backtest de las copas del país (reajusta el modelo cada 4 semanas)...")
def get_domestic_backtest(country: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Igual que get_cup_backtest, pero con el modelo de un país y sus copas nacionales."""
    y = current_season_start()
    cups = domestic.country_cup_results(country, [y - 3, y - 2, y - 1, y])
    start = pd.Timestamp(year=y - 1, month=7, day=1)
    preds = cup_backtest.walk_forward_cups(_country_histories(country), cups, start,
                                           cup_comps=domestic.country_cups(country),
                                           post_fit=domestic.apply_fallback, xi=DEFAULT_XI, **domestic.MODEL_KW)
    prior = cups[cups["date"] < start].rename(columns={"cup": "comp"})
    return preds, prior


def show_table(df: pd.DataFrame, column_config: dict | None = None, **kw):
    """st.dataframe con porcentajes legibles.

    El formato "percent" de Streamlit muestra dos decimales (50.55%), una
    precisión que el modelo no tiene. Aquí se redondea antes: enteros para
    probabilidades y un decimal para EV, stake, ROI y CLV, que son números chicos.
    """
    # Columnas sin nombre propio: "equipo" -> "Equipo", "a_favor" -> "A favor"
    names = {c: str(c).replace("_", " ").capitalize() for c in df.columns if str(c).islower()}
    column_config = names | (column_config or {})
    df = df.copy()
    for name, cfg in column_config.items():
        fmt = cfg.get("type_config", {}).get("format") if isinstance(cfg, dict) else None
        if fmt == "percent" and name in df.columns:
            small = str(name).lower().startswith(("ev", "stake", "roi", "clv"))
            df[name] = pd.to_numeric(df[name], errors="coerce").round(3 if small else 2)
    return st.dataframe(df, hide_index=True, width="stretch", column_config=column_config, **kw)


PLAYER_COLS = {
    "jugador": "Jugador", "pos": "Pos",
    "disp": st.column_config.NumberColumn("Disponible", format="percent", help="Según el Fantasy (lesiones, dudas)"),
    "min_por_partido": st.column_config.NumberColumn("Min/partido", format="%.0f"),
    "goles": st.column_config.NumberColumn("Goles", format="%d"),
    "xg": st.column_config.NumberColumn("xG", format="%.1f"),
    "penales": st.column_config.CheckboxColumn("Penales"),
    "Anota": st.column_config.NumberColumn("Anota", format="percent"),
    "Anota 2+": st.column_config.NumberColumn("Anota 2+", format="percent"),
    "Asistencia": st.column_config.NumberColumn("Asistencia", format="percent"),
    "Gol o asistencia": st.column_config.NumberColumn("Gol o asist.", format="percent"),
    "Tarjeta": st.column_config.NumberColumn("Tarjeta", format="percent"),
    "remates_esp": st.column_config.NumberColumn("Remates esp.", format="%.1f", help="Estimado: el Fantasy no publica remates"),
    "Remates 1+": st.column_config.NumberColumn("Remates 1+", format="percent"),
    "Remates 2+": st.column_config.NumberColumn("Remates 2+", format="percent"),
    "Remates 3+": st.column_config.NumberColumn("Remates 3+", format="percent"),
    "a_puerta_esp": st.column_config.NumberColumn("A puerta esp.", format="%.1f"),
    "A puerta 1+": st.column_config.NumberColumn("A puerta 1+", format="percent"),
    "A puerta 2+": st.column_config.NumberColumn("A puerta 2+", format="percent"),
    "tacleadas_esp": st.column_config.NumberColumn("Tacleadas esp.", format="%.1f"),
    "Tacleadas 1+": st.column_config.NumberColumn("Tacleadas 1+", format="percent"),
    "Tacleadas 2+": st.column_config.NumberColumn("Tacleadas 2+", format="percent"),
    "Tacleadas 3+": st.column_config.NumberColumn("Tacleadas 3+", format="percent"),
}

# Qué columnas mostrar según el tipo de prop elegido
# Tipos de props de jugador. "espn" = todas las competiciones; "fpl" = solo Premier (Fantasy).
PROP_VIEWS = {
    "Remates y a puerta": ("espn", ["jugador", "grupo", "titular_pct", "min_esp", "remates_90", "remates_esp", "Remates 1+",
                                    "Remates 2+", "Remates 3+", "a_puerta_esp", "A puerta 1+", "A puerta 2+"],
                           "remates_esp"),
    "Tarjetas y faltas": ("espn", ["jugador", "grupo", "titular_pct", "tarjetas_total", "tarjetas_esp", "Tarjeta",
                                   "faltas_esp", "Faltas 2+"], "Tarjeta"),
    "Goles y asistencias": ("fpl", ["jugador", "pos", "disp", "min_por_partido", "goles", "xg", "penales", "Anota",
                                    "Anota 2+", "Asistencia", "Gol o asistencia"], "Anota"),
    "Tacleadas": ("fpl", ["jugador", "pos", "disp", "min_por_partido", "tacleadas_esp", "Tacleadas 1+",
                          "Tacleadas 2+", "Tacleadas 3+"], "tacleadas_esp"),
}
PLAYER_COLS.update({
    "grupo": st.column_config.TextColumn("Pos", help="D defensa, M medio, F delantero"),
    "titular_pct": st.column_config.NumberColumn("Titular", format="percent", help="% de sus partidos como titular"),
    "remates_90": st.column_config.NumberColumn("Remates/90", format="%.1f"),
    "min_esp": st.column_config.NumberColumn("Min. esp.", format="%.0f", help="Minutos que suele jugar"),
    "tarjetas_total": st.column_config.NumberColumn("Tarjetas (temp.)", format="%d"),
    "tarjetas_esp": st.column_config.NumberColumn("Tarjetas esp.", format="%.2f"),
    "faltas_esp": st.column_config.NumberColumn("Faltas esp.", format="%.1f"),
    "Tarjeta": st.column_config.NumberColumn("Tarjeta", format="percent"),
    "Faltas 2+": st.column_config.NumberColumn("Faltas 2+", format="percent"),
})


@st.cache_data(ttl=6 * 3600, show_spinner="Descargando estadísticas de jugadores de ESPN (solo la primera vez tarda)...")
def get_espn_rates(code: str) -> pd.DataFrame:
    return espn.player_rates(espn.load_player_log(code))


def prop_kinds(c: str) -> list[str]:
    return [k for k, (src, _, _) in PROP_VIEWS.items() if (src == "espn" and c in espn.SLUGS) or (src == "fpl" and c == "E0")]


def espn_ready(c: str, key: str) -> bool:
    """Los datos de ESPN se bajan solo cuando el usuario lo pide la primera vez (tarda ~30 s por liga)."""
    if c not in espn.SLUGS:
        return False
    if espn.cached_events(espn.SLUGS[c]) > 0 or st.session_state.get(f"espn_ok_{c}"):
        return True
    st.info("Para estos props hay que descargar las estadísticas por partido de esta competición desde ESPN. "
            "Tarda unos 30 segundos la primera vez; después se guarda y solo baja los partidos nuevos.")
    if st.button("Descargar estadísticas de jugadores", key=f"espn_btn_{key}"):
        st.session_state[f"espn_ok_{c}"] = True
        return True
    return False


def player_block(c, home, away, lam, mu, kind: str, top: int = 15):
    """Props de los dos equipos de un partido, del tipo elegido. Devuelve (tabla, columnas, orden) o None."""
    src, cols, sort_key = PROP_VIEWS[kind]
    out = []
    if src == "fpl":
        players = get_players()
        if players is None:
            st.warning("No se pudo descargar la información del Fantasy Premier League.")
            return None
        for team, goals, rival in ((home, lam, away), (away, mu, home)):
            pp = player_props(players, team, goals, top=top, sort_by=sort_key)
            out.append(pp.assign(equipo=team, rival=rival))
    else:
        try:
            rates = get_espn_rates(c)
        except Exception as e:  # noqa: BLE001
            st.warning(f"No se pudo descargar de ESPN ({e}).")
            return None
        for team, rival in ((home, away), (away, home)):
            et = espn.espn_team(team, rates)
            if et is None:
                st.caption(f"No encontré a {team} en los datos de ESPN.")
                continue
            pp = espn.match_props(rates, et, top=top)
            out.append(pp.assign(equipo=team, rival=rival))
    out = [o for o in out if not o.empty]
    if not out:
        return None
    df = pd.concat(out, ignore_index=True)
    return df, [x for x in cols if x in df.columns], sort_key


PROP_NOTES = {
    "Remates y a puerta": "Datos reales por partido de ESPN. Tasa por 90 minutos de cada jugador, encogida hacia la "
                          "media de su posición, por los minutos que suele jugar (de titular si suele serlo).",
    "Tarjetas y faltas": "Datos de ESPN. Las tarjetas individuales casi no se pueden predecir: en el backtest el modelo "
                         "apenas mejora a 'la media de su posición', y no conoce al árbitro. Úsalo con mucha cautela.",
    "Goles y asistencias": "Fantasy Premier League: reparte los goles esperados del equipo según el xG de cada jugador y "
                           "su probabilidad de jugar.",
    "Tacleadas": "Fantasy Premier League: tacleadas por 90 minutos encogidas hacia la media de su posición, por sus "
                 "minutos esperados. No se ajusta por rival.",
}


@st.cache_data(ttl=1800, show_spinner="Buscando próximos partidos...")
def get_fixtures(codes: tuple[str, ...], days: int, xi: float) -> pd.DataFrame:
    """Próximos partidos (calendario + cuotas cuando existan), en UTC."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    until = now + pd.Timedelta(days=days)
    try:
        fd = load_fixtures()
    except Exception:  # noqa: BLE001 - sin cuotas igual mostramos el calendario
        fd = pd.DataFrame()
    team_lists = {}
    for c in codes:
        if LEAGUES[c].source in ("fd_main", "fd_extra"):
            try:
                h = get_history(c)
                team_lists[c] = sorted(set(h["home"]) | set(h["away"]))
            except Exception:  # noqa: BLE001
                team_lists[c] = []
    europe_tl = None
    if any(LEAGUES[c].source == "cups" for c in codes):
        try:
            europe_tl = get_europe_model(xi)[0].team_league
        except Exception:  # noqa: BLE001 - sin modelo europeo igual listamos el resto de partidos
            europe_tl = None
    domestic_tl = {}
    for c in codes:
        if LEAGUES[c].source == "dcup":
            try:
                domestic_tl[c] = get_domestic_model(LEAGUES[c].country, DEFAULT_XI)[0].team_league
            except Exception:  # noqa: BLE001 - sin modelo igual listamos los partidos con nombres de ESPN
                domestic_tl[c] = {}
    fx = upcoming.assemble([c for c in codes if LEAGUES[c].source != "api"], now, until, fd, team_lists, europe_tl,
                           domestic_tl=domestic_tl)

    # The Odds API: solo en ligas donde faltan cuotas (para cuidar los 500 créditos/mes)
    if odds_api.get_key():
        for c in codes:
            if not odds_api.has_sport(c):
                continue
            league_rows = fx[fx["league"] == c] if not fx.empty else fx
            no_fd_odds = LEAGUES[c].source in ("cups", "dcup", "api") or c in ("MEX", "USA")
            missing = (not league_rows.empty) and (~league_rows["has_odds"].astype(bool)).any()
            if not (no_fd_odds or missing):
                continue
            try:
                ext = odds_api.events_to_frame(odds_api.fetch_events(c), c)
            except Exception as e:  # noqa: BLE001
                st.session_state["odds_api_error"] = str(e)
                break
            fx = upcoming.attach_external_odds(fx, ext, c, now, until, team_lists, europe_tl, domestic_tl)
    if HAS_API:
        client = api_football.ApiFootball.from_env()
        extra = []
        for c in codes:
            if LEAGUES[c].source != "api":
                continue
            try:
                e = client.load_fixtures_with_odds(c)
            except Exception:  # noqa: BLE001 - p. ej. el plan gratis no da la temporada actual
                continue
            if not e.empty:
                extra.append(e.assign(has_odds=True))
        if extra:
            fx = pd.concat([fx, *extra], ignore_index=True).sort_values("date")
    fx.attrs["fetched_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    return fx



_DIAS = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


def local_label(ts: pd.Series) -> pd.Series:
    """UTC -> hora local para mostrar, p. ej. 'Mar 08/12 11:45'."""
    loc = ts.dt.tz_localize("UTC").dt.tz_convert(DISPLAY_TZ)
    return loc.map(lambda t: f"{_DIAS[t.weekday()]} {t:%d/%m %H:%M}" if pd.notna(t) else "")


@st.cache_data(show_spinner="Corriendo backtest (reajusta el modelo cada semana)...")
def run_backtest(code: str, test_start: str, xi: float, ridge: float) -> pd.DataFrame:
    hist = played(load_league(code, seasons_back=5))
    return walk_forward(hist, test_start, xi=xi, model_kw={"ridge": ridge})


def refresh_upcoming(history: bool = False) -> None:
    """Botón "Actualizar": borra el caché de calendario y cuotas y vuelve a descargarlos.

    Con history=True también baja de nuevo los resultados de esta temporada y
    reajusta los modelos (tarda más: es lo que pasaría solo cada 6 horas).
    """
    n = forget_downloads(history=history)
    get_fixtures.clear()
    if history:
        st.cache_data.clear()
        st.cache_resource.clear()
    st.session_state["refresh_msg"] = (
        f"Listo: se borraron {n} archivos en caché y se volvió a descargar "
        + ("todo lo de esta temporada." if history else "el calendario y las cuotas.")
    )



# --------------------------------------------------------------------------- #
# Portada: barra superior (marca, secciones y ajustes) y, debajo, el titular
# --------------------------------------------------------------------------- #
hero = st.container(key="hero")
topbar = hero.container(key="topbar", horizontal=True, vertical_alignment="center")
topbar.html(ui.brand(), width="content")
available = [c for c, lg in LEAGUES.items() if lg.source != "api" or HAS_API or odds_api.get_key()]
# Los ajustes van a la derecha, pero hay que leer "Ligas que sigues" antes de armar
# las secciones: este contenedor les reserva su lugar en medio.
nav = topbar.container(key="nav", horizontal=True, wrap=False, vertical_alignment="center", gap="small")
settings = topbar.popover("Ajustes", key="settings")
with settings.expander("Ligas que sigues"):
    codes = st.multiselect(
        "Ligas", available, default=[c for c in available if LEAGUES[c].default],
        format_func=lambda c: LEAGUES[c].name, label_visibility="collapsed",
    )
with settings.expander("Filtros de picks"):
    days_ahead = st.slider("Próximos días", 1, 7, 4, help="Solo muestra partidos desde hoy hasta dentro de N días.")
    min_ev = st.slider("EV mínimo", 0.0, 0.20, 0.03, 0.01, format="%.2f")
    odds_range = st.slider("Rango de cuotas", 1.1, 10.0, (1.4, 5.0), 0.1)
with settings.expander("Modelo"):
    auto_w = st.toggle(
        "Peso del modelo automático", value=True,
        help="Cada liga usa el peso modelo/mercado que mejor pronosticó en su backtest del último año "
             "(se recalcula solo cada semana). Apágalo para fijar uno tú.",
    )
    manual_w = st.slider("Peso del modelo vs. mercado", 0.0, 1.0, 0.3, 0.05, disabled=auto_w,
                         help="1.0 = confiar solo en el modelo. 0.0 = confiar solo en la cuota.")
    auto_params = st.checkbox("Parámetros del modelo automáticos (por liga)", value=True)
    manual_xi = st.number_input("Decaimiento temporal (xi)", 0.0, 0.01, DEFAULT_XI, 0.0001, format="%.4f",
                                disabled=auto_params,
                                help="Más alto = el modelo olvida más rápido los partidos viejos.")
with settings.expander("Datos"):
    st.caption("Los resultados y modelos se renuevan solos cada 6 horas. Si acaba de terminar una jornada "
               "y no quieres esperar, actualiza todo aquí (tarda 1-3 minutos).")
    st.button("Actualizar resultados y modelos", on_click=refresh_upcoming, kwargs={"history": True},
              width="stretch")
if odds_api.get_key():
    left = odds_api.credits_left()
    settings.caption("Cuotas extra: The Odds API" + (f" ({left} créditos restantes este mes)" if left is not None else ""))
if st.session_state.get("odds_api_error"):
    settings.warning(st.session_state["odds_api_error"])


def go_to(key: str) -> None:
    """Abre la competición elegida en el menú de una sección."""
    st.session_state["view"] = st.session_state[key]


def go_home() -> None:
    st.session_state["view"] = "ALL"


# Cada sección es un menú con sus competiciones. "view" recuerda cuál estás viendo;
# si dejas de seguir esa liga, se vuelve a Inicio.
groups_here = [g for g in GROUPS if any(group_of(c) == g for c in codes)]
view = st.session_state.get("view", "ALL")
if view not in codes:
    view = "ALL"
with nav:
    st.button("Inicio", type="tertiary", on_click=go_home, key="nav_home")
    for n, g in enumerate(groups_here):
        in_group = sorted((c for c in codes if group_of(c) == g),
                          key=lambda c: GROUPS[g].index(c) if c in GROUPS[g] else 99)
        st.menu_button(g, in_group, type="tertiary", key=f"nav_{n}", on_click=go_to, args=(f"nav_{n}",),
                       format_func=lambda c: LEAGUES[c].name)
st.html(ui.current_section("home" if view == "ALL" else groups_here.index(group_of(view))))
view_codes = codes if view == "ALL" else [view]


# --------------------------------------------------------------------------- #
# Automejora: parámetros por liga
# --------------------------------------------------------------------------- #
def auto_tune(league_codes: list[str], force: bool = False) -> None:
    """Reajusta (xi, ridge, w_model) de las ligas cuyo ajuste caducó.

    La comprobación es barata (lee data/tuning.json), así que se puede llamar
    en cada recarga; el ajuste de verdad solo corre una vez por semana por liga
    o cuando hay al menos 10 partidos nuevos.
    """
    hs = {}
    for c in league_codes:
        if not tuning.tunable(c):
            continue
        try:
            hs[c] = get_history(c)
        except Exception:  # noqa: BLE001 - sin datos no hay nada que ajustar
            continue
    current = tuning.load_all()
    stale = [c for c in hs if force or tuning.is_stale(current.get(c), hs[c])]
    if not stale:
        return
    bar = st.progress(0.0, text="Automejora: ajustando parámetros por liga con los últimos resultados...")
    tuning.tune_stale({c: hs[c] for c in stale}, force=True,
                      progress=lambda f, name: bar.progress(f, text=f"Automejora: ajustando {name}..." if name else "Listo"))
    bar.empty()


if codes:
    auto_tune(codes)
TUNED = tuning.load_all()


def P(c: str) -> tuning.Tuned:
    return TUNED.get(c, tuning.Tuned(c))


def XI(c: str) -> float:
    return P(c).xi if auto_params else manual_xi


def RIDGE(c: str) -> float:
    return P(c).ridge if auto_params else 3.0


def W(c: str) -> float:
    return P(c).w_model if auto_w else manual_w


def load_models(codes) -> dict[str, DixonColes]:
    models = {}
    for c in codes:
        try:
            models[c] = get_model(c, XI(c), RIDGE(c))
        except Exception as e:  # noqa: BLE001 - mostramos el error de la liga y seguimos con las demás
            msg = str(e)
            if LEAGUES[c].source == "api":
                st.info(f"{LEAGUES[c].name}: sin resultados gratis de la temporada actual (tu plan de API-Football "
                        "solo da 2022-2024), así que no hay modelo. En Picks verás sus partidos con las "
                        "probabilidades del mercado.")
                continue
            st.warning(f"{LEAGUES[c].name}: no se pudo cargar ({msg})")
    return models


def team_form(c: str, team: str) -> str | None:
    """Forma reciente en su liga. En copas se busca la liga doméstica del equipo."""
    try:
        if LEAGUES[c].source == "cups":
            lg = get_europe_model(DEFAULT_XI)[0].team_league.get(team)
            return recent_form(get_history(lg), team) if lg else None
        if LEAGUES[c].source == "dcup":
            lg = get_domestic_model(LEAGUES[c].country, DEFAULT_XI)[0].team_league.get(team)
            return recent_form(get_history(lg), team) if lg else None
        return recent_form(get_history(c), team)
    except Exception:  # noqa: BLE001
        return None


def pick_reasons(c: str, home: str, away: str, market: str, odds: float, p_model: float, p_market: float) -> str:
    """Razonamiento de un pick como lista en Markdown."""
    model = load_models([c]).get(c)
    if model is None:
        return "Sin modelo para esta competición."
    w = W(c)
    cup = is_cup(c)
    lines = explain_pick(
        model, home, away, market, float(odds), float(p_model), float(p_market),
        w * float(p_model) + (1 - w) * float(p_market), w,
        is_cup=cup, team_league=model.team_league if cup else None,
        domestic=LEAGUES[c].source == "dcup",
        league_names={k: v.name for k, v in LEAGUES.items()},
        form={home: team_form(c, home), away: team_form(c, away)},
        backtest_gain=P(c).gain_vs_market,
    )
    return "\n".join(f"- {x}" for x in lines)


def analyze_by_league(models, fixtures: pd.DataFrame):
    """Como analyze_fixtures, pero cada liga con SU peso modelo/mercado."""
    summaries, sels = [], []
    for c, fx in fixtures.groupby("league", sort=False):
        s, b = analyze_fixtures(models, fx, W(c) if c in LEAGUES else 0.3)
        summaries.append(s)
        sels.append(b)
    summary = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    sel = pd.concat([b for b in sels if not b.empty], ignore_index=True) if any(not b.empty for b in sels) else pd.DataFrame()
    if not summary.empty:
        summary = summary.sort_values("date").reset_index(drop=True)
    return summary, sel


def market_editor(probs: dict[str, float], key: str):
    """Tabla de mercados con prob., cuota justa y una columna para escribir tu cuota y ver el EV."""
    mk = pd.DataFrame({"mercado": list(probs), "prob": list(probs.values())})
    mk["cuota_justa"] = mk["prob"].map(fair_odds)
    mk["prob"] = mk["prob"].round(3)  # solo para mostrar: el EV usa la probabilidad exacta
    mk["tu_cuota"] = None
    edited = st.data_editor(
        mk, hide_index=True, width="stretch", disabled=["mercado", "prob", "cuota_justa"],
        column_config={
            "mercado": "Mercado",
            "prob": st.column_config.NumberColumn("Prob.", format="percent"),
            "cuota_justa": st.column_config.NumberColumn("Cuota justa", format="%.2f"),
            "tu_cuota": st.column_config.NumberColumn("Tu cuota", min_value=1.01, format="%.2f"),
        }, key=key,
    )
    for _, r in edited.dropna(subset=["tu_cuota"]).iterrows():
        p = probs[r["mercado"]]
        ev = expected_value(p, r["tu_cuota"])
        st.write(f"{r['mercado']} @ {r['tu_cuota']:.2f}: EV {ev:+.1%}, stake 1/4 Kelly {kelly(p, r['tu_cuota']):.1%}")


# Mercados que se revisan para "lo más probable" (los que la gente más juega)
HIGHLIGHT = ["1", "X", "2", "1X", "X2", "12", "Over 1.5", "Over 2.5", "Under 2.5", "Under 3.5",
             "BTTS Sí", "BTTS No", "Local Over 0.5", "Visitante Over 0.5", "Local Over 1.5", "Visitante Over 1.5",
             "1X y Over 1.5", "X2 y Over 1.5", "1X y Under 3.5", "X2 y Under 3.5"]
MARKET_LABELS = {"1": "Gana local", "X": "Empate", "2": "Gana visitante", "BTTS Sí": "Ambos anotan: sí",
                 "BTTS No": "Ambos anotan: no", "1T Over 0.5": "Gol en el 1er tiempo"}


def nice(mk: str, home: str, away: str) -> str:
    """Nombre legible: 'Local Over 1.5' -> 'Barcelona más de 1.5 goles', '1X' -> 'Barcelona o empate'."""
    if mk in MARKET_LABELS:
        return MARKET_LABELS[mk].replace("local", home).replace("visitante", away)
    head, _, tail = mk.partition(" y ")
    dc = {"1X": f"{home} o empate", "X2": f"Empate o {away}", "12": "No hay empate",
          "1": f"Gana {home}", "2": f"Gana {away}"}
    txt = dc.get(head, head) + (f" y {tail}" if tail else "")
    txt = txt.replace("Local", home).replace("Visitante", away).replace("Ambos anotan", "ambos anotan")
    txt = re.sub(r"\b(Over|Under) (\d\.5)", lambda m: ("más de " if m[1] == "Over" else "menos de ") + m[2] + " goles", txt)
    return txt[:1].upper() + txt[1:]


def render_summary(c, home, away, lam, mu, probs, ht, odds_row):
    where = LEAGUES[c].name if c in LEAGUES else c
    if odds_row is not None and pd.notna(odds_row.get("date")):
        where += ", " + local_label(pd.Series([odds_row["date"]])).iloc[0]

    w_model = W(c)
    mkt = market_probs_from_row(odds_row) if odds_row is not None else {}
    # Mismo criterio que la pestaña Picks: EV mínimo y rango de cuotas de Ajustes
    with_value = {
        sel for sel, (odds, p_mkt) in mkt.items()
        if expected_value(w_model * probs[sel] + (1 - w_model) * p_mkt, odds) >= min_ev
        and odds_range[0] <= odds <= odds_range[1]
    }
    more = [("Más de 2.5 goles", probs["Over 2.5"]), ("Ambos anotan", probs["BTTS Sí"]),
            ("Gol en el 1er tiempo", ht["Primer tiempo"]["1T Over 0.5"])]
    st.html(ui.scoreboard(home, away, where, lam, mu, probs, mkt, with_value, more))

    # ¿Conviene el ML (ganador a 90 minutos) de cada equipo?
    st.markdown("#### ¿Conviene apostar al ganador (ML)?")
    gain = P(c).gain_vs_market
    ml_cols = st.columns(2)
    for col, sel, team in zip(ml_cols, ("1", "2"), (home, away)):
        odds, p_mkt = mkt[sel] if sel in mkt else (None, None)
        v = moneyline_verdict(probs[sel], p_mkt, odds, w_model, min_ev, *odds_range,
                              model_adds=None if gain is None else gain > 0.0005)
        col.html(ui.verdict(team, v["estado"], v["texto"]))

    left, right = st.columns(2)
    with left:
        st.markdown("#### Lo más probable")
        cand = {k: probs[k] for k in HIGHLIGHT if k in probs}
        cand["1T Over 0.5"] = ht["Primer tiempo"]["1T Over 0.5"]
        top = sorted(((k, v) for k, v in cand.items() if 0.55 <= v <= 0.93), key=lambda kv: -kv[1])[:6]
        st.html(ui.likely([(nice(k, home, away), v) for k, v in top]))
        st.caption("Si tu casa paga más que la cuota justa, hay valor según el modelo.")
    with right:
        st.markdown("#### Contra el mercado")
        if not mkt:
            st.write("Este partido aún no tiene cuotas publicadas. Usa la columna 'Cuota justa': "
                     "si tu casa paga más, el modelo ve valor.")
        else:
            rows = []
            for sel, (odds, p_mkt) in mkt.items():
                p = w_model * probs[sel] + (1 - w_model) * p_mkt
                rows.append({"Selección": nice(sel, home, away), "Cuota": odds, "Modelo": probs[sel],
                             "Mercado": p_mkt, "EV": expected_value(p, odds)})
            df = pd.DataFrame(rows).sort_values("EV", ascending=False)
            show_table(df, column_config={
                "Cuota": st.column_config.NumberColumn(format="%.2f"),
                "Modelo": st.column_config.NumberColumn(format="percent"),
                "Mercado": st.column_config.NumberColumn(format="percent", help="Probabilidad de la cuota sin margen"),
                "EV": st.column_config.NumberColumn(format="percent",
                                                    help=f"Con {w_model:.0%} modelo y {1 - w_model:.0%} mercado"),
            })
            good = df[df["Selección"].isin([nice(k, home, away) for k in with_value])]
            if not good.empty:
                best = good.iloc[0]
                sel = next(k for k in mkt if nice(k, home, away) == best["Selección"])
                st.html(ui.verdict(f"Mejor opción: {best['Selección']}", "si",
                                   f"Cuota {best['Cuota']:.2f}, EV {best['EV']:+.1%}."))
                with st.expander("Por qué este pick"):
                    st.markdown(pick_reasons(c, home, away, sel, best["Cuota"], probs[sel], mkt[sel][1]))
            else:
                st.caption("Ninguna selección pasa tus filtros de EV mínimo y rango de cuotas.")


def render_match(c: str, home: str, away: str, prefix: str, odds_row: pd.Series | None = None):
    """Análisis completo de un partido: resumen arriba y todos los mercados en pestañas."""
    model = load_models([c]).get(c)
    if model is None:
        return
    m = model.score_matrix(home, away)
    lam, mu = model.expected_goals(home, away)
    probs = markets_from_matrix(m)

    groups = group_markets(probs)
    ht = halftime_markets(lam, mu, get_half_split(c, XI(c)))
    render_summary(c, home, away, lam, mu, probs, ht, odds_row)

    st.markdown("#### Todos los mercados")
    st.caption("Escribe la cuota de tu casa en cualquier mercado para ver el EV. Aquí el EV usa solo el "
               "modelo (sin mezclar con el mercado), así que tiende a exagerar el valor.")
    tab_names = list(groups) + ["Medio tiempo", "Marcador exacto", "Córners", "Tarjetas", "Remates y faltas", "Jugadores"]
    tabs = dict(zip(tab_names, st.tabs(tab_names)))
    key = f"{prefix}_{c}_{home}_{away}"
    for g, gp in groups.items():
        with tabs[g]:
            market_editor(gp, key=f"ed_{g}_{key}")
    with tabs["Medio tiempo"]:
        split = get_half_split(c, XI(c))
        st.caption(f"En esta liga cae el {split.f_home:.0%} de los goles del local y el {split.f_away:.0%} "
                   "de los del visitante en el primer tiempo.")
        for g, gp in ht.items():
            st.markdown(f"**{g}**")
            market_editor(gp, key=f"ed_{g}_{key}")
    with tabs["Marcador exacto"]:
        left, right = st.columns([2, 3])
        with left:
            st.markdown("**Marcadores más probables**")
            show_table(
                pd.DataFrame(top_scores(m, 10), columns=["marcador", "prob"]).assign(cuota_justa=lambda d: 1 / d["prob"]),
                column_config={"prob": st.column_config.NumberColumn("Prob.", format="percent"),
                               "cuota_justa": st.column_config.NumberColumn("Cuota justa", format="%.2f")})
        with right:
            st.markdown("**Matriz de marcadores**")
            st.html(ui.score_grid(m, home, away))

    for stat, label in (("corners", "Córners"), ("cards", "Tarjetas")):
        with tabs[label]:
            cmod = get_count_model(c, stat, XI(c))
            if cmod is None:
                st.info(f"No hay datos gratis de {label.lower()} para esta competición "
                        "(pasa con Champions, Liga MX y MLS).")
                continue
            el, ev_ = cmod.expected(home, away)
            a1, a2, a3 = st.columns(3)
            a1.metric(f"{label} {home}", f"{el:.1f}")
            a2.metric(f"{label} {away}", f"{ev_:.1f}")
            a3.metric("Total", f"{el + ev_:.1f}")
            market_editor(count_markets(cmod.matrix(home, away), stat), key=f"ed_{stat}_{key}")
            st.caption("Mucho azar: en backtests el modelo mejora poco sobre el promedio de la liga. "
                       + ("En tarjetas pesa mucho el árbitro, que el modelo todavía no considera. "
                          "Tarjetas = amarillas + rojas." if stat == "cards" else ""))

    with tabs["Remates y faltas"]:
        any_data = False
        for stat, label, note in (
            ("shots", "Remates", "Todos los tiros, vayan o no a puerta."),
            ("sot", "Remates a puerta", "Tiros que el portero tuvo que atajar o que fueron gol."),
            ("fouls", "Faltas", "Faltas cometidas por cada equipo."),
        ):
            cmod = get_count_model(c, stat, XI(c))
            if cmod is None:
                continue
            any_data = True
            st.markdown(f"**{label}** · {note}")
            el, ev_ = cmod.expected(home, away)
            a1, a2, a3 = st.columns(3)
            a1.metric(f"{label} {home}", f"{el:.1f}")
            a2.metric(f"{label} {away}", f"{ev_:.1f}")
            a3.metric("Total", f"{el + ev_:.1f}")
            market_editor(count_markets(cmod.matrix(home, away), stat), key=f"ed_{stat}_{key}")
        if any_data:
            st.caption("Mismo modelo que córners (ataque y defensa por equipo, binomial negativa), con remates, "
                       "remates a puerta y faltas por partido de football-data. Aquí la señal es más fuerte que en "
                       "córners: en backtest 2024-2026 el modelo pronosticó claramente mejor que el promedio de la liga.")
        else:
            st.info("No hay remates ni faltas gratis para esta competición (football-data solo los da en las ligas "
                    "europeas principales; no en copas, Liga MX ni MLS).")

    with tabs["Jugadores"]:
        kinds = prop_kinds(c)
        if not kinds:
            st.info("No hay estadísticas gratis de jugadores para esta competición.")
        else:
            kind = st.radio("Tipo de prop", kinds, horizontal=True, key=f"pk_{key}")
            if PROP_VIEWS[kind][0] == "fpl" or espn_ready(c, key):
                res = player_block(c, home, away, lam, mu, kind)
                if res:
                    df, keep, _ = res
                    for team in (home, away):
                        st.markdown(f"**{team}**")
                        show_table(df[df["equipo"] == team][keep], column_config=PLAYER_COLS)
                    st.caption(PROP_NOTES[kind] + " No sabe la alineación: revísala antes de apostar (sale ~1 hora "
                               "antes). Si el jugador no es titular, su probabilidad real es mucho menor.")


def current_fixtures() -> pd.DataFrame:
    if not codes:
        return pd.DataFrame()
    fx = get_fixtures(tuple(codes), days_ahead, DEFAULT_XI)
    if not fx.empty:
        # El caché dura 30 min: quitamos los que empezaron desde entonces
        now = pd.Timestamp.now(tz="UTC").tz_localize(None)
        d = fx["date"]
        fx = fx[(d >= now) | ((d == d.dt.normalize()) & (d >= now.normalize()))].reset_index(drop=True)
    return fx


FX_COLS = ["fecha", "liga", "home", "away", "xg_home", "xg_away", "p_1", "p_X", "p_2", "ml", "p_1X", "p_X2",
           "p_over25", "p_btts", "gol_1t", "corners", "cards", "has_odds"]
FX_CONFIG = {
    "fecha": "Fecha", "liga": "Liga",
    "home": "Local", "away": "Visitante",
    "ml": st.column_config.TextColumn("ML con valor", help="¿Conviene apostar al ganador? Equipo, cuota y EV, "
                                      "con tus filtros. 'No' = ninguno de los dos vale a la cuota actual."),
    "xg_home": st.column_config.NumberColumn("Goles esp. L", format="%.2f"),
    "xg_away": st.column_config.NumberColumn("Goles esp. V", format="%.2f"),
    "p_1": st.column_config.NumberColumn("1", format="percent"),
    "p_X": st.column_config.NumberColumn("X", format="percent"),
    "p_2": st.column_config.NumberColumn("2", format="percent"),
    "p_1X": st.column_config.NumberColumn("1X", format="percent"),
    "p_X2": st.column_config.NumberColumn("X2", format="percent"),
    "gol_1t": st.column_config.NumberColumn("Gol 1T", format="percent"),
    "p_over25": st.column_config.NumberColumn("Over 2.5", format="percent"),
    "p_btts": st.column_config.NumberColumn("Ambos anotan", format="percent"),
    "corners": st.column_config.NumberColumn("Córners esp.", format="%.1f"),
    "cards": st.column_config.NumberColumn("Tarjetas esp.", format="%.1f"),
    "has_odds": st.column_config.CheckboxColumn("Cuotas", help="Si ya hay cuotas publicadas"),
}


def enrich(summary: pd.DataFrame) -> pd.DataFrame:
    """Añade fecha local, nombre de liga, gol en 1T y córners/tarjetas esperados."""
    s = summary.assign(
        liga=summary["league"].map(lambda c: LEAGUES[c].name if c in LEAGUES else c),
        fecha=local_label(summary["date"]),
    )

    def expected_total(r, stat):
        if pd.isna(r["xg_home"]) or r["league"] not in LEAGUES:
            return None
        cmod = get_count_model(r["league"], stat, XI(r["league"]))
        return sum(cmod.expected(r["home"], r["away"])) if cmod else None

    def goal_1t(r):
        if pd.isna(r["xg_home"]):
            return None
        split = get_half_split(r["league"], XI(r["league"])) if r["league"] in LEAGUES else HalfSplit()
        return halftime_markets(r["xg_home"], r["xg_away"], split)["Primer tiempo"]["1T Over 0.5"]

    def ml(r):
        if pd.isna(r["xg_home"]):
            return "Sin modelo"
        if sels.empty or not r["has_odds"]:
            return "Sin cuota"
        x = sels[(sels["league"] == r["league"]) & (sels["home"] == r["home"]) & (sels["away"] == r["away"])
                 & sels["market"].isin(["1", "2"])]
        x = x[(x["ev"] >= min_ev) & (x["odds"] >= odds_range[0]) & (x["odds"] <= odds_range[1])]
        if x.empty:
            return "No"
        b = x.sort_values("ev").iloc[-1]
        team = r["home"] if b["market"] == "1" else r["away"]
        return f"{team} {b['odds']:.2f} ({b['ev']:+.0%})"

    s["ml"] = s.apply(ml, axis=1)
    s["gol_1t"] = s.apply(goal_1t, axis=1)
    s["corners"] = s.apply(expected_total, axis=1, stat="corners")
    s["cards"] = s.apply(expected_total, axis=1, stat="cards")
    return s


def fixtures_table(s: pd.DataFrame, fixtures: pd.DataFrame, key: str, show_league: bool):
    """Tabla de partidos; al tocar una fila se abre su análisis completo debajo."""
    cols = [c for c in FX_COLS if show_league or c != "liga"]
    event = show_table(s[cols].reset_index(drop=True), on_select="rerun", selection_mode="single-row", key=key,
                       column_config=FX_CONFIG)
    picked = event.selection.rows if event is not None else []
    if picked:
        r = s.iloc[picked[0]]
        if pd.isna(r["xg_home"]):
            st.info("Este partido no tiene modelo (liga sin resultados gratis).")
        else:
            fxr = fixtures[(fixtures["league"] == r["league"]) & (fixtures["home"] == r["home"])
                           & (fixtures["away"] == r["away"])]
            with st.container(border=True):
                render_match(r["league"], r["home"], r["away"], key, fxr.iloc[0] if len(fxr) else None)


@st.fragment
def fixtures_list(s: pd.DataFrame, value: pd.DataFrame, fixtures: pd.DataFrame) -> None:
    """Lista de partidos con casillas 1 X 2; al tocar uno se abre su análisis encima.

    Es un fragmento: al tocar un partido solo se vuelve a correr esta función y
    no la página entera, así que el análisis abre rápido.
    """
    if view == "ALL":
        sections = [(g, [(c, LEAGUES[c].name) for c in codes if group_of(c) == g]) for g in groups_here]
    else:
        sections = [("", [(view, LEAGUES[view].name)])]
    html = ui.matches_html(s, value, sections, DISPLAY_TZ, titles=view == "ALL")
    sig = hashlib.md5(html.encode()).hexdigest()
    picked = match_list(data={"html": html, "sig": sig}, key=f"list_{view}", on_open_change=lambda: None).open
    if not picked:
        return
    rows = s[s.apply(ui.match_id, axis=1) == picked]
    if rows.empty:
        return
    r = rows.iloc[0]

    def body():
        if pd.isna(r["xg_home"]):
            st.info("Este partido no tiene modelo (liga sin resultados gratis).")
            return
        fxr = fixtures[fixtures.apply(ui.match_id, axis=1) == picked]
        render_match(r["league"], r["home"], r["away"], "dlg", fxr.iloc[0] if len(fxr) else None)

    st.dialog("Análisis del partido", width="large")(body)()


def remember(summary: pd.DataFrame, sels: pd.DataFrame, value: pd.DataFrame) -> None:
    """Guarda predicciones y picks (tracker) una vez por cambio, no en cada clic."""
    if summary.empty:
        return
    sig = (len(summary), round(float(summary["p_1"].fillna(0).sum()), 4), len(value),
           tuple(sorted({c: W(c) for c in summary["league"].unique() if c in LEAGUES}.items())))
    if st.session_state.get("logged_sig") == sig:
        return
    try:
        tracker.log_predictions(summary, sels, {c: W(c) for c in summary["league"].unique() if c in LEAGUES})
        tracker.log_picks(value)
        st.session_state["logged_sig"] = sig
    except OSError:
        pass  # p. ej. el CSV abierto en Excel: no es grave, se guarda la próxima vez


# --------------------------------------------------------------------------- #
# Encabezado y cálculo compartido por las pestañas
# --------------------------------------------------------------------------- #
all_fx = current_fixtures()
# Solo los partidos de la competición que se está viendo
upcoming_fx = all_fx[all_fx["league"].isin(view_codes)].reset_index(drop=True) if not all_fx.empty else all_fx

if not codes:
    hero.html(ui.headline("Fut picks", "Elige qué ligas seguir", "Abre Ajustes, arriba, y agrega al menos una."))
    st.stop()

note = ""
if view != "ALL":
    p = P(view)
    if LEAGUES[view].source == "cups":
        note = "Modelo europeo conjunto (21 ligas + copas). Su backtest está en Rendimiento."
    elif LEAGUES[view].source == "dcup":
        note = ("Modelo del país: todas sus divisiones con datos + sus copas, en la misma escala. "
                "Su backtest está en Rendimiento.")
    elif p.status == "tuned":
        note = (f"Automejora: modelo ajustado para esta liga (xi {p.xi:.4f}, ridge {p.ridge:g}), peso del modelo "
                f"{p.w_model:.0%} frente al mercado. Último ajuste: {p.tuned_at[:10]}.")
    elif tuning.tunable(view):
        note = "Automejora: todavía sin datos suficientes para ajustar esta liga; usa parámetros de fábrica."
    else:
        note = "Sin modelo propio: se muestran las probabilidades del mercado."

fetched = all_fx.attrs.get("fetched_at") if hasattr(all_fx, "attrs") else None
fetched_txt = (pd.Timestamp(fetched).tz_convert(DISPLAY_TZ).strftime("%d/%m %H:%M") if fetched else "sin datos")
if st.session_state.get("refresh_msg"):
    st.toast(st.session_state.pop("refresh_msg"))

models = load_models(view_codes)
fixtures = upcoming_fx
if fixtures.empty:
    summary, sels = pd.DataFrame(), pd.DataFrame()
else:
    summary, sels = analyze_by_league(models, fixtures)
value = filter_value(sels, min_ev, *odds_range)
remember(summary, sels, value)

n_odds = int(fixtures["has_odds"].sum()) if not fixtures.empty else 0
span = "las próximas 24 horas" if days_ahead == 1 else f"los próximos {days_ahead} días"
if view == "ALL":
    kicker = "Análisis de fútbol, partido por partido"
    title = (f"{len(value)} {'pick' if len(value) == 1 else 'picks'} con valor en {span}" if len(value)
             else f"Sin picks con valor en {span}")
    detail = f"{len(fixtures)} partidos de {len(codes)} competiciones, {n_odds} con cuota."
else:
    kicker, title = group_of(view), LEAGUES[view].name
    detail = (f"{len(fixtures)} partidos en {span}, {n_odds} con cuota y {len(value)} con valor." if len(fixtures)
              else f"Sin partidos en {span}.")
with hero:
    st.html(ui.headline(kicker, title, detail, ui.floating_picks(summary, value, nice, DISPLAY_TZ)))
    st.button("Actualizar cuotas", key="refresh", on_click=refresh_upcoming,
              help="Vuelve a bajar el calendario y las cuotas ahora mismo. Las cuotas de The Odds API solo se "
                   "piden de nuevo si tienen más de 1 hora, para no gastar créditos.")
    st.html(f'<p class="fp-updated">Datos del {fetched_txt}, hora de CDMX</p>')
if note:
    st.caption(note)

tab_picks, tab_games, tab_match, tab_ratings, tab_perf, tab_help = st.tabs(
    ["Picks", "Partidos", "Analizar", "Equipos", "Rendimiento", "Cómo funciona"]
)

PICK_CONFIG = {
    "fecha": "Fecha", "liga": "Liga", "partido": "Partido",
    "market": "Mercado", "odds": st.column_config.NumberColumn("Cuota", format="%.2f"),
    "p_model": st.column_config.NumberColumn("Prob. modelo", format="percent"),
    "p_market": st.column_config.NumberColumn("Prob. mercado", format="percent"),
    "p_final": st.column_config.NumberColumn("Prob. final", format="percent"),
    "ev": st.column_config.NumberColumn("EV", format="percent"),
    "stake": st.column_config.NumberColumn("Stake (1/4 Kelly)", format="percent",
                                           help="% del bankroll sugerido, con tope de 5%"),
}


def picks_table(v: pd.DataFrame, show_league: bool, key: str) -> None:
    """Los picks en una sola tabla, para ordenar o descargar."""
    show = v.assign(
        liga=v["league"].map(lambda c: LEAGUES[c].name if c in LEAGUES else c),
        fecha=local_label(v["date"]),
        partido=v["home"] + " vs " + v["away"],
        stake=v["kelly"],
    )
    cols = ["fecha", "liga", "partido", "market", "odds", "p_model", "p_market", "p_final", "ev", "stake"]
    if not show_league:
        cols.remove("liga")
    show_table(show[cols], column_config=PICK_CONFIG, key=key)


def picks_cards(v: pd.DataFrame, show_league: bool, key: str) -> None:
    """Una tarjeta por pick, con su razonamiento plegado dentro."""
    for i, (_, r) in enumerate(v.iterrows()):
        where = local_label(pd.Series([r["date"]])).iloc[0]
        if show_league:
            where = f"{LEAGUES[r['league']].name if r['league'] in LEAGUES else r['league']}, {where}"
        with st.container(border=True, key=f"pick_{key}_{i}"):
            st.html(ui.pick_card(nice(r["market"], r["home"], r["away"]), f"{r['home']} vs {r['away']}", where, r))
            # Las razones solo se calculan para los primeros: cada una consulta el modelo
            if i < 15:
                with st.expander("Por qué este pick"):
                    st.markdown(pick_reasons(r["league"], r["home"], r["away"], r["market"], r["odds"],
                                             r["p_model"], r["p_market"]))


# --------------------------------------------------------------------------- #
# Picks: solo lo apostable, con su porqué
# --------------------------------------------------------------------------- #
with tab_picks:
    if not value.empty:
        h1, h2 = st.columns([3, 1], vertical_alignment="center")
        h1.caption("La probabilidad final supera lo que paga la cuota, según tus filtros de EV y cuotas.")
        picks_view = h2.segmented_control("Ver picks como", ["Tarjetas", "Tabla"], default="Tarjetas",
                                          key="picks_view", label_visibility="collapsed", width="stretch") or "Tarjetas"
        show_picks = picks_table if picks_view == "Tabla" else picks_cards
    if fixtures.empty:
        st.info(f"No hay partidos en los próximos {days_ahead} días. Sube 'Próximos días' en Ajustes, 'Filtros de picks'.")
    elif value.empty:
        st.info("Ninguna selección pasa tus filtros. No apostar también es una opción. Si quieres ver más, baja el "
                "'EV mínimo' en Ajustes, 'Filtros de picks'.")
    elif view == "ALL":
        # Agrupados por sección, en el mismo orden que el menú
        for g in groups_here:
            vg = value[value["league"].map(group_of) == g]
            if not vg.empty:
                st.subheader(g, anchor=False)
                show_picks(vg, show_league=True, key=f"picks_{g}")
    else:
        show_picks(value, show_league=False, key=f"picks_{view}")
    if not value.empty:
        st.caption("La cuota es la media del mercado. Busca la mejor disponible: a veces es la diferencia entre "
                   "EV positivo y negativo. En los backtests el mercado ganó al modelo en casi todas las ligas: con el peso "
                   "automático, las ligas donde el modelo no aporta casi no generan picks, y es a propósito.")
    if view == "ALL" and not fixtures.empty:
        rows = []
        for c in sorted(codes, key=lambda c: list(GROUPS).index(group_of(c))):
            fx_c = fixtures[fixtures["league"] == c]
            if fx_c.empty:
                continue
            rows.append({
                "Sección": group_of(c), "Competición": LEAGUES[c].name, "Partidos": len(fx_c),
                "Con cuotas": int(fx_c["has_odds"].sum()),
                "Picks": int((value["league"] == c).sum()) if not value.empty else 0,
                "Peso modelo": W(c),
            })
        with st.expander("Resumen por competición", expanded=False):
            show_table(pd.DataFrame(rows), column_config={
                "Peso modelo": st.column_config.NumberColumn(format="percent",
                                                             help="Cuánto pesa el modelo frente a la cuota"),
            })

    # Props de jugadores de toda la jornada (solo viendo una competición: bajar datos de todas tardaría)
    if view != "ALL" and not summary.empty and prop_kinds(view):
        st.subheader("Props de jugadores")
        kind = st.radio("Tipo de prop", prop_kinds(view), horizontal=True, key=f"pk_main_{view}")
        if PROP_VIEWS[kind][0] == "fpl" or espn_ready(view, "main"):
            rows = []
            for _, r in summary.dropna(subset=["xg_home"]).iterrows():
                res = player_block(view, r["home"], r["away"], r["xg_home"], r["xg_away"], kind, top=6)
                if res:
                    df, keep, sort_key = res
                    rows.append(df.assign(fecha=local_label(pd.Series([r["date"]])).iloc[0]))
            if rows:
                top = pd.concat(rows).sort_values(sort_key, ascending=False).head(25)
                show_cols = ["fecha", "equipo", "rival"] + [x for x in keep if x not in ("pos", "grupo", "min_por_partido", "goles", "xg", "penales")]
                show_table(top[show_cols], column_config=PLAYER_COLS)
                st.caption(PROP_NOTES[kind] + " No hay cuotas gratis de props: compara la probabilidad con lo que paga "
                           "tu casa (cuota justa = 1 / probabilidad).")


# --------------------------------------------------------------------------- #
# Partidos: todos los próximos, con su análisis al tocarlos
# --------------------------------------------------------------------------- #
with tab_games:
    if summary.empty:
        st.info(f"No hay partidos en los próximos {days_ahead} días para esta sección. "
                "Sube 'Próximos días' o usa la pestaña 'Analizar'.")
    else:
        s = enrich(summary)
        h1, h2 = st.columns([3, 1], vertical_alignment="center")
        intro = ('<p class="fp-soft" style="margin:0">Toca un partido para ver su análisis. A la derecha de cada equipo '
                'van sus goles esperados. <mark>Amarillo</mark> es una selección con valor.</p>')
        games_view = h2.segmented_control("Ver partidos como", ["Lista", "Tabla"], default="Lista",
                                          key="games_view", label_visibility="collapsed", width="stretch") or "Lista"
        if games_view == "Lista":
            h1.html(intro)
            fixtures_list(s, value, fixtures)
        else:
            h1.caption("Todas las columnas, incluidos córners y tarjetas. Marca una fila para abrir su análisis debajo.")
            fixtures_table(s, fixtures, f"fx_{view}", show_league=view == "ALL")
        if "solo_mercado" in summary.columns and summary["solo_mercado"].fillna(False).any():
            st.caption("Los partidos sin goles esperados (por ejemplo Arabia) no tienen modelo porque no hay "
                       "resultados gratis: sus probabilidades son las de la cuota del mercado sin margen.")
        unknown = summary[~summary["known_teams"].astype(bool)]
        if not unknown.empty:
            st.caption(f"{len(unknown)} partido(s) incluyen un equipo sin historial (ascendido o nombre distinto); "
                       "el modelo lo trata como equipo promedio, desconfía de esas predicciones.")


def league_picker(key: str, only=None) -> str | None:
    """En una competición concreta no hace falta elegir liga; en 'Todas', sí."""
    opts = [c for c in view_codes if only is None or only(c)]
    if not opts:
        return None
    if view != "ALL":
        return opts[0]
    return st.selectbox("Liga", opts, format_func=lambda c: LEAGUES[c].name, key=key)


# --------------------------------------------------------------------------- #
# Analizar un partido cualquiera
# --------------------------------------------------------------------------- #
with tab_match:
    if codes:
        mode = st.radio("¿Qué partido quieres analizar?", ["De los próximos partidos", "Elegir equipos a mano"],
                        horizontal=True, key="m_mode")
        if mode == "De los próximos partidos":
            if upcoming_fx.empty:
                st.info("No hay próximos partidos para esta competición. Sube 'Próximos días' o elige equipos a mano.")
            else:
                labels = [f"{local_label(pd.Series([r['date']])).iloc[0]} · {r['home']} vs {r['away']}"
                          + (f" · {LEAGUES[r['league']].name if r['league'] in LEAGUES else r['league']}" if view == "ALL" else "")
                          for _, r in upcoming_fx.iterrows()]
                i = st.selectbox("Partido", range(len(labels)), format_func=lambda k: labels[k], key=f"m_fx_{view}")
                r = upcoming_fx.iloc[i]
                if r["league"] in LEAGUES and LEAGUES[r["league"]].source == "api":
                    st.info("Esta liga no tiene modelo (no hay resultados gratis). Solo puedes ver su cuota en Picks.")
                else:
                    render_match(r["league"], r["home"], r["away"], "up", r)
        else:
            c = league_picker("m_lg", only=lambda x: LEAGUES[x].source != "api")
            model = load_models([c]).get(c) if c else None
            if model:
                col1, col2 = st.columns(2)
                home = col1.selectbox("Local", model.teams, key=f"m_home_{c}")
                away = col2.selectbox("Visitante", [t for t in model.teams if t != home], key=f"m_away_{c}")
                render_match(c, home, away, "man")
            elif c is None:
                st.info("Esta competición no tiene modelo propio.")


# --------------------------------------------------------------------------- #
# Ratings
# --------------------------------------------------------------------------- #
with tab_ratings:
    c = league_picker("r_lg", only=lambda x: LEAGUES[x].source != "api") if codes else None
    if c is None and codes:
        st.info("Esta competición no tiene modelo (no hay resultados gratis), así que no hay ratings.")
    if c:
        which = st.radio("Estadística", ["Goles", "Córners", "Tarjetas"], horizontal=True)
        model = load_models([c]).get(c) if which == "Goles" else None
        if which != "Goles":
            cmod = get_count_model(c, "corners" if which == "Córners" else "cards", XI(c))
            if cmod is None:
                st.info("Esta liga no trae esa estadística en los datos gratis.")
            else:
                st.caption(f"Por partido contra un rival promedio. Ajustado con {cmod.n_matches} partidos.")
                show_table(cmod.ratings(), column_config={
                    "a_favor_esp": st.column_config.NumberColumn(f"{which} a favor", format="%.2f"),
                    "en_contra_esp": st.column_config.NumberColumn(f"{which} en contra", format="%.2f"),
                })
        if model and is_cup(c):
            if LEAGUES[c].source == "cups":
                st.markdown("**Nivel de cada liga** según el modelo europeo (se aprende de los cruces en copas europeas)")
                strength = league_strength(model)
            else:
                st.markdown("**Nivel de cada división** del país (se aprende de ascensos, descensos y cruces de copa). "
                            "Los equipos de divisiones sin datos nunca quedan por encima de la más baja que tenemos.")
                strength = league_strength(model, other_label="Divisiones sin datos (amateurs, 3ª/4ª...)")
            show_table(strength, column_config={
                "ataque": st.column_config.NumberColumn("Ataque", format="%.2f"),
                "defensa": st.column_config.NumberColumn("Defensa (neg. = mejor)", format="%.2f"),
                "fuerza": st.column_config.NumberColumn("Fuerza", format="%.2f"),
                "goles_a_favor_esp": st.column_config.NumberColumn("Goles a favor esp.", format="%.2f"),
                "goles_en_contra_esp": st.column_config.NumberColumn("Goles en contra esp.", format="%.2f"),
            })
            st.markdown("**Equipos** (todas las ligas en la misma escala)")
        if model:
            st.caption(f"Ajustado con {model.n_matches} partidos. Ventaja de local: "
                       f"{math.exp(model.home_adv) - 1:+.0%} goles. "
                       f"rho = {model.rho:.3f}")
            show_table(
                model.ratings(),
                column_config={
                    "ataque": st.column_config.NumberColumn("Ataque", format="%.2f"),
                    "defensa": st.column_config.NumberColumn("Defensa (neg. = mejor)", format="%.2f"),
                    "goles_a_favor_esp": st.column_config.NumberColumn("Goles a favor esp.", format="%.2f"),
                    "goles_en_contra_esp": st.column_config.NumberColumn("Goles en contra esp.", format="%.2f"),
                    "fuerza": st.column_config.NumberColumn("Fuerza", format="%.2f"),
                },
            )


# --------------------------------------------------------------------------- #
# Rendimiento: backtest, automejora y aciertos reales
# --------------------------------------------------------------------------- #
def render_cup_backtest(c: str) -> None:
    """Backtest de una copa: modelo contra frecuencia base, cobertura y calibración."""
    domestic_cup = LEAGUES[c].source == "dcup"
    slug = c if domestic_cup else LEAGUES[c].fixture_slug
    try:
        preds, prior = get_domestic_backtest(LEAGUES[c].country) if domestic_cup else get_cup_backtest()
    except Exception as e:  # noqa: BLE001
        st.warning(f"No se pudo correr el backtest de copas ({e}).")
        return
    r = cup_backtest.report(preds, slug, prior)
    if not r:
        st.info("No hay partidos de esta copa en el periodo de prueba.")
        return
    a, b, c3, d = st.columns(4)
    a.metric("Partidos probados", r["partidos"], help=f"Del {r['desde']} al {r['hasta']}, sin usar información del futuro")
    b.metric("Log-loss 1X2", f"{r['ll_modelo']:.3f}", delta=f"{r['ll_modelo'] - r['ll_base']:+.3f} vs base",
             delta_color="inverse", help="Base = predecir siempre la frecuencia histórica de 1/X/2 en esta copa")
    c3.metric("Acierto del favorito", f"{r['acierto_favorito']:.0%}")
    d.metric("Equipos con datos de liga", f"{r['con_datos']:.0%}", help="Partidos donde ambos equipos juegan en una liga que tenemos")
    better = r["ll_modelo"] < r["ll_base"] - 0.005
    over_better = r["ll_over_modelo"] < r["ll_over_base"]
    st.markdown(
        f"En 1X2 el modelo {'sí distingue a los equipos mejor que la base' if better else 'apenas mejora a la base'} "
        f"({r['ll_modelo']:.3f} contra {r['ll_base']:.3f}; menor es mejor). En Over/Under 2.5 "
        f"{'también mejora' if over_better else 'no mejora'} a la base ({r['ll_over_modelo']:.3f} contra "
        f"{r['ll_over_base']:.3f}): predijo {r['over_predicho']:.0%} de overs y pasaron {r['over_real']:.0%}."
    )
    if not r["por_cobertura"].empty:
        st.markdown("**Según de dónde vienen los equipos**: el modelo es más fiable cuando conoce la liga de ambos.")
        show_table(r["por_cobertura"], column_config={
            "ll_modelo": st.column_config.NumberColumn("LL modelo", format="%.3f"),
            "ll_base": st.column_config.NumberColumn("LL base", format="%.3f"),
            "acierto_favorito": st.column_config.NumberColumn("Acierto favorito", format="percent"),
        })
    st.markdown("**Calibración**: cuando el favorito tenía X% según el modelo, ¿cuántas veces ganó?")
    show_table(r["calibracion"], column_config={
        "predicho": st.column_config.NumberColumn("Predicho", format="percent"),
        "real": st.column_config.NumberColumn("Real", format="percent"),
    })
    st.caption("No hay cuotas históricas gratis de copas, así que aquí no se puede medir si el modelo le gana al "
               "mercado. Esa prueba la irá haciendo la sección 'En vivo' con las cuotas de The Odds API.")


def live_metrics(c: str) -> dict:
    try:
        return tracker.score(c, get_results(c))
    except Exception:  # noqa: BLE001 - sin resultados (p. ej. sin conexión) no hay métricas
        return {"partidos": 0, "picks": 0}


with tab_perf:
    if codes:
        st.markdown(
            "Aquí ves qué tan bien funciona el modelo **en cada competición**, de dos formas: el backtest del último "
            "año (lo que usa la automejora para elegir parámetros) y lo que ha pasado de verdad con las predicciones "
            "que la app ha ido guardando desde que la usas."
        )
        if view == "ALL":
            rows = []
            for c in sorted(codes, key=lambda c: list(GROUPS).index(group_of(c))):
                p, live = P(c), live_metrics(c)
                rows.append({
                    "Sección": group_of(c), "Competición": LEAGUES[c].name,
                    "Automejora": {"tuned": "ajustada", "default": "de fábrica"}.get(p.status, p.status)
                                  if tuning.tunable(c) else "no aplica",
                    "xi": p.xi, "ridge": p.ridge, "Peso modelo": p.w_model,
                    "Partidos backtest": p.n_matches,
                    "LL modelo": p.logloss_model, "LL mercado": p.logloss_market, "LL mezcla": p.logloss_blend,
                    "Partidos reales": live.get("partidos", 0),
                    "Acierto favorito": live.get("acierto_favorito"),
                    "Picks reales": live.get("picks", 0), "ROI real": live.get("roi"), "CLV real": live.get("clv"),
                })
            show_table(pd.DataFrame(rows), column_config={
                "xi": st.column_config.NumberColumn(format="%.4f"),
                "Peso modelo": st.column_config.NumberColumn(format="percent"),
                "LL modelo": st.column_config.NumberColumn(format="%.4f", help="Log-loss 1X2, menor es mejor"),
                "LL mercado": st.column_config.NumberColumn(format="%.4f"),
                "LL mezcla": st.column_config.NumberColumn(format="%.4f"),
                "Acierto favorito": st.column_config.NumberColumn(format="percent"),
                "ROI real": st.column_config.NumberColumn(format="percent"),
                "CLV real": st.column_config.NumberColumn(format="percent"),
            })
            if st.button("Reajustar todas ahora"):
                auto_tune(codes, force=True)
                st.rerun()
        else:
            c = view
            p, live = P(c), live_metrics(c)
            st.subheader("Backtest de la copa" if is_cup(c) else "Automejora (backtest del último año)")
            if is_cup(c):
                render_cup_backtest(c)
            elif not tuning.tunable(c):
                st.info("Esta competición no se reajusta automáticamente: no tiene resultados gratis de la temporada actual.")
            elif p.logloss_model is None:
                st.info("Todavía no hay ajuste para esta liga (faltan partidos con cuotas en el último año).")
            else:
                a, b, c3, d = st.columns(4)
                a.metric("Peso del modelo", f"{p.w_model:.0%}")
                b.metric("LL modelo", f"{p.logloss_model:.4f}",
                         delta=(f"{p.logloss_model - p.logloss_default:+.4f} vs fábrica" if p.logloss_default else None),
                         delta_color="inverse")
                c3.metric("LL mercado", f"{p.logloss_market:.4f}")
                d.metric("LL mezcla", f"{p.logloss_blend:.4f}" if p.logloss_blend else "-")
                verdict = ("el modelo aporta algo encima del mercado" if (p.gain_vs_market or 0) > 0.0005
                           else "el modelo no mejora al mercado, así que casi todo el peso va a la cuota")
                st.caption(f"{p.n_matches} partidos probados. xi {p.xi:.4f}, ridge {p.ridge:g}. En esta liga {verdict}. "
                           f"Último ajuste: {p.tuned_at[:16].replace('T', ' ')}.")
                if st.button("Reajustar ahora"):
                    auto_tune([c], force=True)
                    st.rerun()

            st.subheader("En vivo (predicciones guardadas por la app)")
            if live.get("partidos", 0) == 0:
                st.write(f"Aún no hay partidos jugados con predicción guardada. Hay {tracker.pending(c)} pendientes: "
                         "cuando se jueguen, aquí verás cómo acertó la app.")
            else:
                a, b, c3, d = st.columns(4)
                a.metric("Partidos evaluados", live["partidos"])
                a2 = live.get("acierto_favorito")
                b.metric("Acierto del favorito", f"{a2:.0%}" if a2 is not None else "-")
                c3.metric("LL modelo / mercado",
                          f"{live['ll_modelo_con_cuota']:.3f} / {live['ll_mercado']:.3f}" if live.get("con_cuota") else f"{live['ll_modelo']:.3f}")
                d.metric("Picks: ROI y CLV",
                         f"{live['roi']:+.0%} / {live['clv']:+.1%}" if live.get("picks") and pd.notna(live.get("clv")) else
                         (f"{live['roi']:+.0%}" if live.get("picks") else "sin picks"))

            if LEAGUES[c].source in ("fd_main", "fd_extra"):
                st.subheader("Backtest a medida")
                start = st.date_input("Probar desde", pd.Timestamp.today() - pd.Timedelta(days=365))
                if st.button("Correr backtest"):
                    st.session_state["bt"] = (c, str(start))
                if st.session_state.get("bt") and st.session_state["bt"][0] == c:
                    bc, bs = st.session_state["bt"]
                    preds = run_backtest(bc, bs, XI(c), RIDGE(c))
                    res = evaluate(preds, W(c), min_ev, *odds_range)
                    s = res["summary"]
                    if not s:
                        st.warning("No hubo partidos con cuotas en ese periodo.")
                    else:
                        a, b, c3, d = st.columns(4)
                        a.metric("Apuestas", s["apuestas"])
                        b.metric("ROI", f"{s['roi']:+.1%}" if s["apuestas"] else "-",
                                 help=f"Error estándar ±{s['roi_error_std']:.1%}: un ROI dentro de ±2 errores de 0 no demuestra nada.")
                        c3.metric("Ganancia (unidades)", f"{s['ganancia_unidades']:+.1f}")
                        d.metric("CLV medio", f"{s['clv_medio']:+.1%}" if pd.notna(s["clv_medio"]) else "sin datos",
                                 help="Positivo = tomaste mejores cuotas que el cierre. El mejor indicador de habilidad real.")
                        st.markdown(
                            f"**Log-loss 1X2** (menor es mejor): modelo {s['logloss_modelo']:.4f}, mercado {s['logloss_mercado']:.4f}, "
                            f"mezcla {s['logloss_mezcla']:.4f} en {s['partidos']} partidos."
                        )
                        bets = res["bets"]
                        if not bets.empty:
                            st.markdown("**Ganancia acumulada (unidades)**")
                            st.line_chart(bets.set_index("date")["profit"].cumsum().rename("ganancia"))
                            st.markdown("**Por mercado**")
                            show_table(res["by_market"])
                        st.markdown("**Calibración del modelo**: si predice 40%, ¿pasa ~40% de las veces?")
                        show_table(res["calibration"].assign(bin=res["calibration"]["bin"].astype(str)))

# --------------------------------------------------------------------------- #
with tab_help, st.container(key="ayuda"):
    basics, topics = ui.split_help(open("docs/como_funciona.md", encoding="utf-8").read())
    st.subheader("Lo básico", anchor=False)
    st.markdown(basics)
    st.subheader("Más a fondo", anchor=False)
    for topic, text in topics:
        with st.expander(topic):
            st.markdown(text)
