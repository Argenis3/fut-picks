"""Piezas visuales de la app: colores, estilos y bloques de HTML.

La portada es una cancha vista desde arriba, en azul plano; debajo, el fondo es liso
para que manden los números. La idea de los datos es una boleta de quiniela: cada partido son tres casillas
1 X 2. Mientras más probable es un resultado, más tinta azul lleva su casilla,
y el amarillo de marcatextos se reserva para una sola cosa: las selecciones
con valor según tus filtros. Si algo está en amarillo, es apostable.

Las funciones de este módulo solo arman texto HTML a partir de números; no
calculan nada del modelo ni llaman a Streamlit (menos `match_list`, que es un
componente con clic). Así se pueden probar sin levantar la app.

Ojo: los nombres de equipos y ligas vienen de internet, así que todo texto
pasa por `esc` antes de meterse en el HTML.
"""

from __future__ import annotations

import math
from html import escape
from pathlib import Path
from typing import Callable

import pandas as pd

# El tema de Streamlit solo admite una fuente por URL; la serif de la portada se carga aparte
SERIF_URL = "https://fonts.googleapis.com/css2?family=Newsreader:opsz,wght@6..72,300..600&display=swap"
CSS_FILE = Path(__file__).with_name("ui.css")

# Colores que el tema de Streamlit no cubre. Cada modo tiene los suyos (el
# oscuro no es el claro invertido). `ink` es la tinta de las casillas en
# formato "r, g, b" para poder variar su opacidad.
TOKENS = {
    "light": {
        "fondo": "#FFFFFF", "hoja": "#F6F8FC", "texto": "#16204A", "suave": "#566081", "linea": "#D3DAEA",
        "ink": "35, 64, 217", "sobre-ink": "#FFFFFF", "marca": "#FFE04A", "sobre-marca": "#16204A",
        "mercado": "#8089A6", "cancha": "#2340D9",
    },
    "dark": {
        "fondo": "#101833", "hoja": "#1A2549", "texto": "#E9EDFA", "suave": "#A5B0D3", "linea": "#33406F",
        "ink": "141, 162, 255", "sobre-ink": "#0B1128", "marca": "#FFD92E", "sobre-marca": "#101833",
        "mercado": "#8791B5", "cancha": "#2438A8",
    },
}

DAYS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre",
          "octubre", "noviembre", "diciembre"]


def esc(x) -> str:
    return escape(str(x), quote=True)


def _ok(x) -> bool:
    return x is not None and not pd.isna(x)


def pct(x, digits: int = 0) -> str:
    return f"{x:.{digits}%}" if _ok(x) else "–"


def styles(mode: str | None) -> str:
    """Hoja de estilos completa: variables del modo (claro u oscuro) + ui.css."""
    tokens = TOKENS["dark" if mode == "dark" else "light"]
    root = "".join(f"--fp-{k}:{v};" for k, v in tokens.items())
    return f"<style>@import url('{SERIF_URL}');\n:root{{{root}}}\n{CSS_FILE.read_text(encoding='utf-8')}</style>"


def brand() -> str:
    return ('<div class="fp-brand"><span class="fp-brand-box" aria-hidden="true"><i>1</i><i>X</i><i>2</i></span>'
            '<span>Fut picks</span></div>')


def current_section(which) -> str:
    """Marca en la barra superior la sección que se está viendo."""
    return f"<style>.st-key-nav_{esc(which)} button {{ box-shadow: inset 0 -3px 0 var(--fp-marca) !important; }}</style>"


def headline(kicker: str, title: str, detail: str, extra: str = "") -> str:
    """Titular de la portada: una línea en serif, el título grande y un detalle."""
    return (f'<div class="fp-hero">{extra}<p class="fp-kicker">{esc(kicker)}</p><h1>{esc(title)}</h1>'
            f'<p class="fp-detail">{esc(detail)}</p></div>')


def floating_picks(summary: pd.DataFrame, value: pd.DataFrame, namer: Callable, tz: str) -> str:
    """Hasta tres picks flotando a los lados del titular, del partido con más EV al de menos.

    Solo se ven en pantallas anchas y repiten lo que ya está en la pestaña Picks,
    por eso los lectores de pantalla los ignoran.
    """
    if value.empty or summary.empty:
        return ""
    rows = {match_id(r): r for _, r in summary.iterrows()}
    out, seen = [], set()
    for _, v in value.iterrows():
        k = match_id(v)
        if k in seen or k not in rows:
            continue
        seen.add(k)
        r, t = rows[k], v["date"].tz_localize("UTC").tz_convert(tz)
        boxes = "".join(cell(m, r[f"p_{m}"], v["market"] == m) for m in ("1", "X", "2"))
        out.append(f'<div class="fp-float"><p>{DAYS[t.weekday()]} {t:%H:%M}</p>'
                   f'<b>{esc(r["home"])}<br>{esc(r["away"])}</b><div class="fp-cells">{boxes}</div>'
                   f'<p><mark>{esc(namer(v["market"], r["home"], r["away"]))}</mark> a {v["odds"]:.2f}</p></div>')
        if len(out) == 3:
            break
    return f'<div class="fp-floats" aria-hidden="true">{"".join(out)}</div>'


# --------------------------------------------------------------------------- #
# Casillas 1 X 2
# --------------------------------------------------------------------------- #
def ink_alpha(p: float) -> float:
    """Probabilidad -> cuánta tinta lleva la casilla. 15% casi vacía, 75% o más llena."""
    return round(min(1.0, max(0.0, (p - 0.15) / 0.60)), 2)


def readable(a: float) -> tuple[float, bool]:
    """Ajusta la tinta para que el número siempre se lea: (tinta, ¿texto invertido?).

    Entre 0.40 y 0.80 ni el texto claro ni el oscuro contrastan bien sobre la
    tinta, así que ese tramo se salta hacia el lado más cercano.
    """
    return (max(a, 0.80), True) if a >= 0.55 else (min(a, 0.40), False)


def cell(label: str, p, value: bool = False, extra: str = "") -> str:
    """Una casilla. `value=True` la pinta de amarillo (hay valor)."""
    if not _ok(p):
        return f'<span class="fp-cell fp-empty"><small>{esc(label)}</small><b>–</b>{extra}</span>'
    a, full = readable(ink_alpha(float(p)))
    cls = "fp-cell" + (" fp-value" if value else " fp-full" if full else "")
    mark = '<span class="fp-sr"> (con valor)</span>' if value else ""
    return (f'<span class="{cls}" style="--a:{a:.2f}"><small>{esc(label)}</small>'
            f"<b>{pct(p)}</b>{mark}{extra}</span>")


# --------------------------------------------------------------------------- #
# Lista de partidos
# --------------------------------------------------------------------------- #
def day_label(ts: pd.Timestamp) -> str:
    return f"{DAYS[ts.weekday()]} {ts.day} de {MONTHS[ts.month - 1]}"


def match_id(r) -> str:
    return "|".join([str(r["league"]), str(r["home"]), str(r["away"])])


def _team(name: str, xg) -> str:
    g = f"{xg:.1f}" if _ok(xg) else ""
    return f'<span class="fp-team"><span>{esc(name)}</span><em>{g}</em></span>'


def match_row(r, value_markets: dict[str, float]) -> str:
    """Un partido. `value_markets`: {mercado: EV} de sus selecciones con valor."""
    over = r.get("p_over25")
    if "Under 2.5" in value_markets and _ok(over):
        goals = cell("Menos de 2.5", 1 - over, True)
    else:
        goals = cell("Más de 2.5", over, "Over 2.5" in value_markets)
    if value_markets:
        ev = max(value_markets.values())
        note = f'<span class="fp-note"><mark>EV {ev:+.1%}</mark></span>'
    elif not r["has_odds"]:
        note = '<span class="fp-note">Sin cuota</span>'
    elif not _ok(r["xg_home"]):
        note = '<span class="fp-note">Solo mercado</span>'
    else:
        note = '<span class="fp-note"></span>'
    return (
        f'<button type="button" class="fp-row" data-id="{esc(match_id(r))}">'
        f'<span class="fp-time">{r["local"]:%H:%M}</span>'
        f'<span class="fp-teams">{_team(r["home"], r["xg_home"])}{_team(r["away"], r["xg_away"])}</span>'
        f'<span class="fp-cells">{cell("1", r["p_1"], "1" in value_markets)}'
        f'{cell("X", r["p_X"], "X" in value_markets)}{cell("2", r["p_2"], "2" in value_markets)}</span>'
        f'<span class="fp-cells fp-more">{goals}{cell("Ambos anotan", r.get("p_btts"))}</span>{note}</button>'
    )


def matches_html(s: pd.DataFrame, value: pd.DataFrame, sections: list[tuple[str, list[tuple[str, str]]]],
                 tz: str, titles: bool = True) -> str:
    """Lista completa: sección > competición > día > partidos.

    `sections` es [(sección, [(código, nombre de liga), ...]), ...] ya en orden.
    """
    marks: dict[str, dict[str, float]] = {}
    if not value.empty:
        for _, v in value.iterrows():
            marks.setdefault(match_id(v), {})[v["market"]] = float(v["ev"])
    s = s.assign(local=s["date"].dt.tz_localize("UTC").dt.tz_convert(tz))
    out = []
    for section, leagues in sections:
        blocks = []
        for code, name in leagues:
            rows = s[s["league"] == code].sort_values("date")
            if rows.empty:
                continue
            body, day = [], None
            for _, r in rows.iterrows():
                d = day_label(r["local"])
                if d != day:
                    body.append(f'<div class="fp-day">{d}</div>')
                    day = d
                body.append(match_row(r, marks.get(match_id(r), {})))
            head = f"<h3>{esc(name)}</h3>" if titles else ""
            blocks.append(f'<section class="fp-league">{head}{"".join(body)}</section>')
        if blocks:
            out.append((f"<h2>{esc(section)}</h2>" if titles else "") + "".join(blocks))
    return f'<div class="fp-list">{"".join(out)}</div>'


_LIST_JS = """
export default function ({ data, parentElement, setTriggerValue }) {
  const root = parentElement.querySelector('.fp-root');
  // Solo se redibuja si cambió algo: así el foco y el scroll se quedan donde estaban.
  if (root.dataset.sig !== data.sig) {
    root.innerHTML = data.html;
    root.dataset.sig = data.sig;
  }
  root.onclick = (e) => {
    const row = e.target.closest('[data-id]');
    if (row) setTriggerValue('open', row.dataset.id);
  };
}
"""


def register_match_list():
    """Componente de la lista de partidos: devuelve en `.open` el id del que se tocó."""
    import streamlit as st

    return st.components.v2.component("futpicks_matches", html='<div class="fp-root"></div>', js=_LIST_JS,
                                      isolate_styles=False)


# --------------------------------------------------------------------------- #
# Picks
# --------------------------------------------------------------------------- #
def bar(label: str, p, kind: str) -> str:
    w = max(0.0, min(1.0, float(p))) if _ok(p) else 0.0
    return (f'<div class="fp-bar fp-{kind}"><span>{esc(label)}</span>'
            f'<i><u style="width:{w:.1%}"></u></i><b>{pct(p)}</b></div>')


def pick_card(selection: str, match: str, where: str, r) -> str:
    """Un pick: qué se apuesta, modelo contra mercado, y cuota, EV y stake."""
    return (
        '<article class="fp-pick">'
        f'<div class="fp-pick-what"><h4><mark>{esc(selection)}</mark></h4><p>{esc(match)}</p>'
        f'<p class="fp-soft">{esc(where)}</p></div>'
        f'<div class="fp-pick-bars">{bar("Modelo", r["p_model"], "model")}{bar("Mercado", r["p_market"], "market")}'
        f'{bar("Final", r["p_final"], "final")}</div>'
        '<dl class="fp-pick-nums">'
        f'<div class="fp-odds"><dt>Cuota</dt><dd>{r["odds"]:.2f}</dd></div>'
        f'<div><dt>EV</dt><dd>{r["ev"]:+.1%}</dd></div>'
        f'<div><dt>Stake</dt><dd>{r["kelly"]:.1%}</dd></div></dl></article>'
    )


# --------------------------------------------------------------------------- #
# Análisis de un partido
# --------------------------------------------------------------------------- #
def scoreboard(home: str, away: str, where: str, lam: float, mu: float, probs: dict[str, float],
               market: dict[str, tuple[float, float]], value: set[str], more: list[tuple[str, float]]) -> str:
    """Marcador de arriba: equipos, goles esperados, las tres casillas grandes con sus cuotas
    y debajo otras probabilidades (`more`)."""
    boxes = ""
    for sel, label in (("1", f"Gana {home}"), ("X", "Empate"), ("2", f"Gana {away}")):
        p = probs[sel]
        odds = f"Justa {1 / p:.2f}" if p > 0 else ""
        if sel in market:
            odds += f"<br>Mercado {market[sel][0]:.2f}"
        boxes += cell(label, p, sel in value, f'<span class="fp-cell-odds">{odds}</span>')
    return (
        f'<div class="fp-board"><p class="fp-soft">{esc(where)}</p>'
        f'<div class="fp-score"><span>{esc(home)}</span><strong>{lam:.1f}<i>-</i>{mu:.1f}</strong>'
        f'<span>{esc(away)}</span></div><p class="fp-soft fp-score-note">Goles esperados</p>'
        f'<div class="fp-cells fp-big">{boxes}</div>'
        f'<div class="fp-cells fp-more fp-extra">{"".join(cell(label, p) for label, p in more)}</div></div>'
    )


def verdict(team: str, state: str, text: str) -> str:
    return f'<div class="fp-verdict fp-{esc(state)}"><b>{esc(team)}</b><p>{esc(text)}</p></div>'


def likely(rows: list[tuple[str, float]]) -> str:
    """'Lo más probable': barra de probabilidad y cuota justa de cada selección."""
    if not rows:
        return '<p class="fp-soft">Ninguna selección pasa del 55%: es un partido muy abierto.</p>'
    body = "".join(
        f'<tr><th scope="row">{esc(name)}<i><u style="width:{p:.1%}"></u></i></th><td>{pct(p)}</td><td>{1 / p:.2f}</td></tr>'
        for name, p in rows)
    return ('<table class="fp-likely"><thead><tr><th>Selección</th><th>Prob.</th><th>Cuota justa</th></tr></thead>'
            f"<tbody>{body}</tbody></table>")


def score_grid(m, home: str, away: str, n: int = 6) -> str:
    """Matriz de marcadores: más tinta = marcador más probable."""
    peak = max(float(m[i][j]) for i in range(n) for j in range(n)) or 1.0
    head = "".join(f'<th scope="col">{j}</th>' for j in range(n))
    body = ""
    for i in range(n):
        tds = ""
        for j in range(n):
            a, full = readable(0.95 * math.sqrt(float(m[i][j]) / peak))
            tds += f'<td class="{"fp-full" if full else ""}" style="--a:{a:.2f}">{float(m[i][j]):.1%}</td>'
        body += f'<tr><th scope="row">{i}</th>{tds}</tr>'
    return (f'<div class="fp-grid"><table><caption>Filas: goles de {esc(home)}. Columnas: goles de {esc(away)}.</caption>'
            f"<thead><tr><td></td>{head}</tr></thead><tbody>{body}</tbody></table></div>")


# --------------------------------------------------------------------------- #
# Ayuda
# --------------------------------------------------------------------------- #
def split_help(md: str) -> tuple[str, list[tuple[str, str]]]:
    """Parte docs/como_funciona.md en (lo básico, [(título, texto), ...]).

    Los párrafos numerados ('**1. Datos.** ...') son lo básico y se muestran
    abiertos; los demás ('**Medio tiempo.** ...') van en desplegables.
    """
    basics, topics = [], []
    for par in (p.strip() for p in md.split("\n\n")):
        if not par or par.startswith("## "):
            continue
        title, sep, text = par.removeprefix("**").partition("**")
        if not par.startswith("**") or not sep or title[:1].isdigit():
            basics.append(par)
        else:
            text = text.strip()
            topics.append((title.rstrip("."), text[:1].upper() + text[1:]))
    return "\n\n".join(basics), topics
