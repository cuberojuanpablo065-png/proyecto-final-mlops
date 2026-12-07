"""API del modelo (model-service) con FastAPI.

Endpoints:
  GET  /health         -> estado del servicio y del modelo
  GET  /model-info     -> versión y métricas del modelo
  GET  /model-card     -> Model Card autogenerada (B.12)
  GET  /metrics        -> métricas operativas (A.6)
  POST /predict        -> predicción de un registro  (API key si está configurada)
  POST /predict/batch  -> predicción de una lista (con límite de tamaño)
  POST /feedback       -> el usuario califica la respuesta (B.9)
  POST /admin/suprimir -> supresión de registros por identificador (B.13, rol admin)
  WS   /ws/predict     -> predicciones por WebSocket
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, ConfigDict

from . import storage
from .features import construir_dataframe
from .metrics import contadores
from .model_loader import modelo_global
from .schemas import (
    InfoModelo,
    LoteEntrada,
    Metricas,
    Prediccion,
    RegistroEntrada,
    RespuestaLote,
    Salud,
)
from .settings import settings

ADMIN_KEY = os.getenv("ADMIN_KEY")


@asynccontextmanager
async def lifespan(app: FastAPI):
    modelo_global.cargar()
    storage.inicializar()
    yield


app = FastAPI(
    title="API - Predicción de aumento de demanda (retail)",
    version="1.0.0",
    description="Predice si las ventas de un (tienda, ítem) aumentarán el próximo período.",
    lifespan=lifespan,
)


@app.middleware("http")
async def medir(request: Request, call_next):
    t0 = time.perf_counter()
    try:
        respuesta = await call_next(request)
    except Exception:
        contadores.registrar_solicitud((time.perf_counter() - t0) * 1000, es_error=True)
        raise
    latencia_ms = (time.perf_counter() - t0) * 1000
    contadores.registrar_solicitud(latencia_ms, es_error=respuesta.status_code >= 500)
    return respuesta


_historial: dict[str, deque] = defaultdict(deque)


def _limite_por_minuto() -> int:
    try:
        n, _ = settings.rate_limit.split("/")
        return int(n)
    except Exception:
        return 60


def limitar_tasa(request: Request) -> None:
    limite = _limite_por_minuto()
    ip = request.client.host if request.client else "desconocido"
    ahora = time.time()
    cola = _historial[ip]
    while cola and ahora - cola[0] > 60:
        cola.popleft()
    if len(cola) >= limite:
        raise HTTPException(status_code=429, detail="Demasiadas solicitudes (límite de tasa)")
    cola.append(ahora)


def verificar_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key:
        if not x_api_key:
            raise HTTPException(status_code=401, detail="Falta la cabecera X-API-Key")
        if x_api_key != settings.api_key:
            raise HTTPException(status_code=403, detail="API key inválida")


PROTEGIDO = [Depends(limitar_tasa), Depends(verificar_api_key)]


def _predecir_df(df):
    if not modelo_global.cargado:
        raise HTTPException(status_code=503, detail="El modelo no está disponible")
    pred = modelo_global.modelo.predict(df)
    proba = modelo_global.modelo.predict_proba(df)[:, 1]
    salidas = []
    for p, pr in zip(pred, proba):
        etiqueta = "sube" if int(p) == 1 else "no sube"
        contadores.registrar_prediccion(etiqueta)
        salidas.append(
            Prediccion(prediccion=int(p), etiqueta=etiqueta, probabilidad=round(float(pr), 4))
        )
    return salidas


@app.get("/health", response_model=Salud)
def health():
    return Salud(estado="ok", modelo_cargado=modelo_global.cargado)


@app.get("/model-info", response_model=InfoModelo)
def model_info():
    if not modelo_global.cargado:
        raise HTTPException(status_code=503, detail="El modelo no está disponible")
    meta = modelo_global.meta
    return InfoModelo(
        modelo=meta.get("mejor_modelo", "desconocido"),
        version_datos=meta.get("version_datos"),
        metrica_principal=meta.get("metrica_principal"),
        metricas=meta.get("metricas_test") or meta.get("metricas"),
    )


@app.get("/model-card")
def model_card():
    """B.12 - Model Card autogenerada a partir del meta y de business.yaml."""
    from datetime import datetime, timezone

    from src.config import cargar_business

    business = cargar_business()
    meta = modelo_global.meta if modelo_global.cargado else {}
    return {
        "nombre": "Predicción de aumento de demanda (retail)",
        "version_modelo": meta.get("mejor_modelo", "desconocido"),
        "version_datos": meta.get("version_datos"),
        "fecha_generacion": datetime.now(timezone.utc).isoformat(),
        "datos_usados": "Store Item Demand Forecasting Challenge (Kaggle), 2013-2017",
        "metrica_tecnica": business.get("metrica_tecnica"),
        "umbral_minimo": business.get("umbral_minimo_metrica"),
        "metricas": meta.get("metricas_test") or meta.get("metricas"),
        "usuario_previsto": business.get("usuario_modelo"),
        "limites_uso": business.get("limites_uso"),
        "generado_por_ia": True,
    }


@app.get("/metrics", response_model=Metricas)
def metrics():
    return Metricas(**contadores.resumen())


@app.post("/predict", response_model=Prediccion, dependencies=PROTEGIDO)
def predict(registro: RegistroEntrada):
    df = construir_dataframe([registro])
    salida = _predecir_df(df)[0]
    storage.guardar_prediccion(
        registro.model_dump(), salida.prediccion, salida.probabilidad,
        modelo_global.meta.get("version_datos"),
    )
    return salida


@app.post("/predict/batch", response_model=RespuestaLote, dependencies=PROTEGIDO)
def predict_batch(lote: LoteEntrada):
    df = construir_dataframe(lote.registros)
    salidas = _predecir_df(df)
    version = modelo_global.meta.get("version_datos")
    for reg, sal in zip(lote.registros, salidas):
        storage.guardar_prediccion(reg.model_dump(), sal.prediccion, sal.probabilidad, version)
    return RespuestaLote(predicciones=salidas)


# --- B.9: feedback del usuario ---------------------------------------------
class FeedbackEntrada(BaseModel):
    model_config = ConfigDict(extra="forbid")
    util: bool
    comentario: str | None = None


@app.post("/feedback")
def feedback(entrada: FeedbackEntrada):
    """B.9 - El usuario califica si la respuesta fue útil."""
    storage.guardar_feedback(entrada.util, entrada.comentario)
    return {"ok": True, "tasa_respuestas_utiles": storage.tasa_respuestas_utiles()}


# --- B.13: supresión por identificador, restringida a rol administrador -----
class SupresionEntrada(BaseModel):
    model_config = ConfigDict(extra="forbid")
    store: int


@app.post("/admin/suprimir")
def admin_suprimir(entrada: SupresionEntrada, x_admin_key: str | None = Header(default=None)):
    """B.13 - Elimina los registros de un identificador (store). Solo admin.

    Deja constancia en la tabla de auditoría.
    """
    if not ADMIN_KEY:
        raise HTTPException(status_code=503, detail="Supresión no configurada (falta ADMIN_KEY)")
    if x_admin_key != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Se requiere rol administrador")
    eliminados = storage.suprimir_por_store(entrada.store)
    return {"ok": True, "store": entrada.store, "registros_eliminados": eliminados}


@app.websocket("/ws/predict")
async def ws_predict(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            datos = await websocket.receive_json()
            try:
                registro = RegistroEntrada(**datos)
            except Exception as exc:
                await websocket.send_json({"error": f"entrada inválida: {exc}"})
                continue
            df = construir_dataframe([registro])
            salida = _predecir_df(df)[0]
            storage.guardar_prediccion(
                registro.model_dump(), salida.prediccion, salida.probabilidad,
                modelo_global.meta.get("version_datos"),
            )
            await websocket.send_json(salida.model_dump())
    except WebSocketDisconnect:
        pass
