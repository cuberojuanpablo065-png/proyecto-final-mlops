"""A.1 - Ingesta y construcción del panel modelable.

Lee la tabla fuente `train.csv` (Store Item Demand Forecasting Challenge,
Kaggle) desde `data/external/`, con columnas (date, store, item, sales).
Agrega las ventas diarias a nivel (tienda, ítem, período) según la
frecuencia configurada (semanal por defecto) y construye un panel por serie
(tienda × ítem) con rezagos (features estrictamente históricos) y el
objetivo binario: ¿las ventas del período AUMENTAN respecto al anterior?

La ingeniería de rezagos es determinista (no se "ajusta" con datos) y se
hace sobre toda la serie usando SOLO el pasado de cada fila, por lo que no
introduce fuga de datos. El escalado/codificación (que sí se ajusta) va
dentro del Pipeline de sklearn, solo con train.

Uso:
    python -m src.ingest                 # versión 1 (según anio_corte_v1)
    python -m src.ingest --simular-v2    # versión 2: incluye años recientes
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .config import RAIZ, cargar_params

# Clave que identifica cada serie temporal.
CLAVE_SERIE = ["store", "item"]


def construir_panel(
    fuente: Path, frecuencia: str, anio_corte: int | None
) -> pd.DataFrame:
    """Construye el panel con rezagos y objetivo desde la tabla fuente."""
    if not fuente.exists():
        raise FileNotFoundError(
            f"No existe la tabla fuente: {fuente}\n"
            "Descargue el dataset Store Item Demand Forecasting (Kaggle) y "
            "coloque train.csv en data/external/ (ver README)."
        )
    df = pd.read_csv(fuente, parse_dates=["date"])

    # 1) Agregar las ventas diarias al período elegido (semana/mes) por serie.
    df["periodo"] = df["date"].dt.to_period(frecuencia).dt.start_time
    d = (
        df.groupby(CLAVE_SERIE + ["periodo"], as_index=False)["sales"]
        .sum()
        .sort_values(CLAVE_SERIE + ["periodo"])
        .reset_index(drop=True)
    )

    # 2) Rezagos por serie (solo pasado).
    g = d.groupby(CLAVE_SERIE)
    d["lag1"] = g["sales"].shift(1)
    d["lag2"] = g["sales"].shift(2)
    d["lag3"] = g["sales"].shift(3)
    d["delta_prev"] = d["lag1"] - d["lag2"]
    d["pct_prev"] = (d["lag1"] - d["lag2"]) / (d["lag2"] + 1.0)

    # 3) Objetivo: ¿las ventas de ESTE período superan a las del anterior?
    d["target"] = (d["sales"] > d["lag1"]).astype(int)

    # 4) Año del período (para la división temporal) y filtrado de filas sin
    #    historia o sin actividad previa (lag1 == 0, ceros triviales).
    d["year"] = d["periodo"].dt.year
    d = d[d["lag1"].notna() & (d["lag1"] > 0)].copy()

    # 5) Versionamiento de datos: la v1 usa años <= corte (si se define).
    if anio_corte is not None:
        d = d[d["year"] <= anio_corte].copy()

    # 6) Tipos y columnas finales.
    d["store"] = d["store"].astype(int)
    d["item"] = d["item"].astype(int)
    for c in ("sales", "lag1", "lag2", "lag3", "delta_prev", "pct_prev"):
        d[c] = d[c].astype(float)
    d["periodo"] = d["periodo"].dt.strftime("%Y-%m-%d")

    columnas = [
        "store", "item", "periodo", "year", "sales",
        "lag1", "lag2", "lag3", "delta_prev", "pct_prev", "target",
    ]
    return d[columnas].reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingesta y construcción del panel")
    parser.add_argument(
        "--simular-v2",
        action="store_true",
        help="Versión 2 de datos: incluye años recientes (sin corte)",
    )
    args = parser.parse_args(argv)

    params = cargar_params()
    cfg = params["datos"]
    fuente = RAIZ / cfg["fuente_externa"]
    destino = RAIZ / cfg["archivo_crudo"]
    destino.parent.mkdir(parents=True, exist_ok=True)

    frecuencia = cfg.get("frecuencia", "W")
    anio_corte = None if args.simular_v2 else cfg.get("anio_corte_v1")
    panel = construir_panel(fuente, frecuencia, anio_corte)
    panel.to_csv(destino, index=False)

    etiqueta = "v2 (todos los años)" if args.simular_v2 else "v1"
    print(
        f"[ingest] Panel {etiqueta} ({frecuencia}): {len(panel):,} filas, "
        f"años {panel['year'].min()}-{panel['year'].max()}, "
        f"{panel['store'].nunique()} tiendas × {panel['item'].nunique()} ítems, "
        f"% 'sube' = {panel['target'].mean():.3f} -> {destino}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
