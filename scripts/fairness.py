"""B.14 - Equidad / desempeño por segmentos.

El problema no involucra personas, así que (según el enunciado) se compara el
desempeño del modelo entre DOS SEGMENTOS de los datos. Aquí se segmenta por
grupo de tiendas (1-5 vs 6-10) y se reporta F1, precision y recall en cada uno
sobre el conjunto de prueba real, para detectar desempeño desigual.

    python -m scripts.fairness
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.config import RAIZ, cargar_business
from src.metricas import calcular_metricas, proba_positiva
from src.preprocess import separar_x_y

MODELO = RAIZ / "models" / "model.joblib"
TEST = RAIZ / "data" / "processed" / "test.csv"


def main() -> int:
    if not (MODELO.exists() and TEST.exists()):
        print("Faltan artefactos (modelo/test). Ejecute: dvc repro")
        return 1

    business = cargar_business()
    metrica = business["metrica_tecnica"]
    modelo = joblib.load(MODELO)
    df = pd.read_csv(TEST)

    segmentos = {
        "tiendas_1_5": df[df["store"] <= 5],
        "tiendas_6_10": df[df["store"] >= 6],
    }
    reporte = {}
    for nombre, sub in segmentos.items():
        X, y = separar_x_y(sub)
        met = calcular_metricas(y, modelo.predict(X), proba_positiva(modelo, X))
        reporte[nombre] = {k: round(v, 4) for k, v in met.items()}
        print(f"[fairness] {nombre:14s} {metrica}={met[metrica]:.4f} n={len(sub)}")

    f1s = [reporte[s][metrica] for s in segmentos]
    brecha = round(max(f1s) - min(f1s), 4)
    reporte["brecha_" + metrica] = brecha
    print(f"[fairness] Brecha de {metrica} entre segmentos: {brecha}")

    out = RAIZ / "reports" / "fairness.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reporte, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[fairness] Guardado: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
