"""El HTML de la interfaz: escapado, casillas con valor, contraste y ayuda."""

import re

import numpy as np
import pandas as pd
import pytest

from futpicks import ui


def _summary(**kw):
    row = {"league": "E0", "date": pd.Timestamp("2026-12-31 14:00"), "home": "Man City", "away": "Arsenal",
           "xg_home": 1.3, "xg_away": 1.2, "p_1": 0.37, "p_X": 0.29, "p_2": 0.34, "p_over25": 0.47, "p_btts": 0.53,
           "has_odds": True}
    return pd.DataFrame([{**row, **kw}])


def _value(market, ev=0.089):
    return pd.DataFrame([{"league": "E0", "home": "Man City", "away": "Arsenal", "market": market, "ev": ev}])


SECTIONS = [("Ligas top", [("E0", "Premier League")])]


def _html(s, v=pd.DataFrame()):
    return ui.matches_html(s, v, SECTIONS, "America/Mexico_City")


def test_nombres_se_escapan():
    html = _html(_summary(home='<img src=x onerror="alert(1)">'))
    assert "<img" not in html and "&lt;img" in html


def test_hora_local_y_dia_en_espanol():
    html = _html(_summary(date=pd.Timestamp("2027-01-01 02:00")))  # 20:00 del día anterior en CDMX
    assert "20:00" in html and "Jueves 31 de diciembre" in html


def test_solo_la_seleccion_con_valor_va_en_amarillo():
    assert "fp-value" not in _html(_summary())
    html = _html(_summary(), _value("2"))
    assert len(re.findall("fp-value", html)) == 1
    assert re.search(r'fp-value"[^>]*><small>2</small><b>34%', html) and "EV +8.9%" in html


def test_under_con_valor_muestra_la_probabilidad_del_under():
    assert re.search(r'fp-value"[^>]*><small>Menos de 2.5</small><b>53%', _html(_summary(), _value("Under 2.5")))


def test_partido_sin_modelo_no_truena():
    html = _html(_summary(xg_home=np.nan, xg_away=np.nan, p_btts=np.nan))
    assert "nan" not in html and "Solo mercado" in html


def _luminance(rgb):
    c = [x / 255 for x in rgb]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_contraste_de_las_casillas(mode):
    """El número se lee (4.5:1 o más) con cualquier cantidad de tinta."""
    t = ui.TOKENS[mode]
    rgb = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]  # noqa: E731
    ink, bg = [int(x) for x in t["ink"].split(",")], rgb(t["fondo"])
    for p in np.linspace(0, 1, 101):
        a, full = ui.readable(ui.ink_alpha(p))
        a = 0.05 + a * 0.95  # igual que en ui.css
        cell = [a * i + (1 - a) * b for i, b in zip(ink, bg)]
        x, y = sorted((_luminance(cell), _luminance(rgb(t["sobre-ink"] if full else t["texto"]))), reverse=True)
        assert (x + 0.05) / (y + 0.05) >= 4.5, p


def test_ayuda_no_pierde_parrafos():
    from futpicks.config import ROOT

    md = (ROOT / "docs" / "como_funciona.md").read_text(encoding="utf-8")
    basics, topics = ui.split_help(md)
    assert basics.startswith("**1. Datos.**") and "Medio tiempo" in dict(topics)
    n = len([p for p in md.split("\n\n") if p.strip() and not p.startswith("## ")])
    assert len(basics.split("\n\n")) + len(topics) == n


def _name(market, home, away):
    return f"{market}: {home} - {away}"


def test_picks_flotantes_uno_por_partido_y_maximo_tres():
    s = pd.concat([_summary(home=f"Local {i}") for i in range(5)], ignore_index=True)
    v = pd.concat([_value("2").assign(home=f"Local {i}", odds=4.2, date=pd.Timestamp("2026-12-31 14:00"))
                   for i in (0, 0, 1, 2, 3)], ignore_index=True)
    html = ui.floating_picks(s, v, _name, "America/Mexico_City")
    assert html.count('class="fp-float"') == 3 and html.count("<b>Local 0<br>") == 1
    assert ui.floating_picks(s, pd.DataFrame(), _name, "America/Mexico_City") == ""


def test_titular_escapa_el_texto():
    assert "<script>" not in ui.headline("<script>", "<script>", "<script>")
