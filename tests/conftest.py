"""Fixtures y datos sintéticos para las pruebas.

Las pruebas usan un panel sintético con el MISMO esquema que el panel real
(tienda × ítem × período con rezagos) y una señal clara, para que `pytest`
corra rápido y sin depender de la descarga de datos.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def generar_datos_sinteticos(n: int = 1600, semilla: int = 42) -> pd.DataFrame:
    """Genera un panel con el esquema real y señal aprendible.

    target = (sales > lag1) coherente con delta_prev (lag1 vs lag2) con 5% de
    ruido, de modo que un modelo supera con holgura el umbral de la rúbrica.
    """
    rng = np.random.default_rng(semilla)
    lag2 = rng.uniform(1, 500, n)
    lag1 = lag2 * rng.uniform(0.5, 1.8, n)          # relación con lag2 -> señal
    lag3 = lag2 * rng.uniform(0.5, 1.5, n)

    sube = lag1 > lag2
    ruido = rng.random(n) < 0.05                      # 5% de etiquetas ruidosas
    target = np.where(ruido, ~sube, sube).astype(int)
    # sales: coherente con el target (sube => sales > lag1)
    factor = np.where(target == 1, rng.uniform(1.01, 1.5, n), rng.uniform(0.5, 0.99, n))
    sales = lag1 * factor

    anios = rng.integers(2013, 2018, n)
    df = pd.DataFrame(
        {
            "store": rng.integers(1, 11, n),
            "item": rng.integers(1, 51, n),
            "periodo": [f"{a}-01-07" for a in anios],
            "year": anios,
            "sales": sales,
            "lag1": lag1,
            "lag2": lag2,
            "lag3": lag3,
            "delta_prev": lag1 - lag2,
            "pct_prev": (lag1 - lag2) / (lag2 + 1.0),
            "target": target,
        }
    )
    return df


@pytest.fixture(scope="session")
def datos_sinteticos() -> pd.DataFrame:
    return generar_datos_sinteticos()
