"""A.2 - Registra el modelo serializado en el Model Registry de MLflow y le
asigna el alias 'champion' (el modelo en producción).

Usa un backend sqlite (mlflow.db) porque el registro de modelos lo requiere.
No reentrena: toma models/model.joblib ya generado.

    python -m scripts.registrar_champion
"""
from __future__ import annotations

import json
import sys

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.config import RAIZ

NOMBRE_REGISTRO = "demanda-retail"
EXPERIMENTO = "demanda-retail-aumento"


def main() -> int:
    mlflow.set_tracking_uri(f"sqlite:///{RAIZ / 'mlflow.db'}")
    mlflow.set_experiment(EXPERIMENTO)

    modelo = joblib.load(RAIZ / "models" / "model.joblib")
    meta = json.loads((RAIZ / "models" / "model_meta.json").read_text(encoding="utf-8"))

    with mlflow.start_run(run_name="champion"):
        for k, v in (meta.get("metricas") or {}).items():
            try:
                mlflow.log_metric(f"test_{k}", float(v))
            except Exception:
                pass
        mlflow.set_tag("seleccion", meta.get("seleccion", ""))
        try:  # MLflow 3.x
            mlflow.sklearn.log_model(
                modelo, name="modelo",
                registered_model_name=NOMBRE_REGISTRO,
                serialization_format="cloudpickle",
            )
        except TypeError:  # MLflow 2.x
            mlflow.sklearn.log_model(
                modelo, artifact_path="modelo",
                registered_model_name=NOMBRE_REGISTRO,
                serialization_format="cloudpickle",
            )

    client = MlflowClient()
    versiones = client.search_model_versions(f"name='{NOMBRE_REGISTRO}'")
    ultima = max(versiones, key=lambda v: int(v.version))
    client.set_registered_model_alias(NOMBRE_REGISTRO, "champion", ultima.version)
    print(f"[mlflow] '{NOMBRE_REGISTRO}' v{ultima.version} -> alias 'champion' asignado.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
