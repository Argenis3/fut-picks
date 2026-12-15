"""Cuotas, probabilidades implícitas, valor esperado y tamaño de apuesta.

Conceptos clave:

- Cuota decimal 2.50 => probabilidad implícita 1/2.50 = 40%.
- Las casas suman más de 100% entre todas las opciones (el "overround" o
  margen). Quitar ese margen ("devig") da la probabilidad "justa" que el
  mercado le asigna a cada resultado.
- Valor esperado (EV) de apostar 1 unidad: p_modelo * cuota - 1.
  EV = +0.05 significa que, si tu probabilidad es correcta, ganas 5 centavos
  por cada peso apostado a largo plazo.
- Kelly: fracción del bankroll que maximiza el crecimiento a largo plazo si tu
  probabilidad fuera exacta. Como NUNCA lo es, se usa una fracción (1/4 Kelly).
"""

from __future__ import annotations

import numpy as np


def implied(odds) -> np.ndarray:
    return 1.0 / np.asarray(odds, dtype=float)


def devig_multiplicative(odds) -> np.ndarray:
    """Quita el margen repartiéndolo proporcionalmente. Simple y suficiente para empezar.

    Mejora futura: método de Shin o "power", que reparten el margen cargando
    más a los favoritos lejanos (longshot bias), más realista.
    """
    p = implied(odds)
    return p / p.sum()


def overround(odds) -> float:
    return float(implied(odds).sum() - 1)


def expected_value(p: float, odds: float) -> float:
    return p * odds - 1


def kelly(p: float, odds: float, fraction: float = 0.25, cap: float = 0.05) -> float:
    """Kelly fraccionado con tope. Devuelve % del bankroll (0.02 = 2%)."""
    b = odds - 1
    if b <= 0:
        return 0.0
    f = (p * odds - 1) / b
    return float(np.clip(f * fraction, 0, cap))


def fair_odds(p: float) -> float:
    return float("inf") if p <= 0 else 1.0 / p


def blend(p_model: float, p_market: float, w_model: float) -> float:
    """Mezcla lineal modelo/mercado.

    Un modelo de goles por sí solo casi nunca es mejor que el mercado. Mezclar
    (por ejemplo 40% modelo, 60% mercado) suele dar mejores probabilidades que
    cualquiera de los dos y reduce los "falsos valores" en cuotas altas.
    """
    return w_model * p_model + (1 - w_model) * p_market
