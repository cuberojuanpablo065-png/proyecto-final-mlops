"""Servicio LLM: explica en lenguaje natural una predicción del modelo.

Flujo: cliente -> llm-service -> model-service (/predict) -> Gemini -> streaming.

Requisitos (A.3): respuesta en streaming, conteo de tokens, costo por solicitud,
reintentos con backoff exponencial (429), límite de tokens, log JSON. En
producción usa el LLM real (Gemini) si GEMINI_API_KEY está definida; si no,
cae a modo simulado (para CI/pruebas sin llave).
"""
from __future__ import annotations

import json
import logging
import sys
import threading
import time

import httpx
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from .settings import settings

BASE = "https://generativelanguage.googleapis.com/v1beta"

_lock = threading.Lock()
_metricas = {"solicitudes": 0, "errores": 0, "latencia_total_ms": 0.0,
             "tokens_entrada": 0, "tokens_salida": 0, "costo_total_usd": 0.0}

logger = logging.getLogger("llm-service")
logging.basicConfig(level=logging.INFO, stream=sys.stdout, format="%(message)s")


def _cargar_precios() -> dict:
    try:
        with open(settings.precios_path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {"precio_input_por_millon": 0.0, "precio_output_por_millon": 0.0}


PRECIOS = _cargar_precios()
app = FastAPI(title="Servicio LLM - explicación de predicciones de demanda", version="1.0.0")


class ExplicacionEntrada(BaseModel):
    model_config = ConfigDict(extra="forbid")
    store: int = Field(..., ge=1, examples=[1])
    item: int = Field(..., ge=1, examples=[1])
    lag1: float = Field(..., gt=0)
    lag2: float | None = None
    lag3: float | None = None


class ErrorReintentable(Exception):
    pass


def _costo(ti: int, to: int) -> float:
    pi = PRECIOS.get("precio_input_por_millon", 0.0)
    po = PRECIOS.get("precio_output_por_millon", 0.0)
    return round(ti / 1e6 * pi + to / 1e6 * po, 6)


def _obtener_prediccion(entrada: ExplicacionEntrada) -> dict:
    try:
        headers = {"X-API-Key": settings.model_api_key} if settings.model_api_key else {}
        r = httpx.post(f"{settings.model_service_url}/predict",
                       json=entrada.model_dump(), headers=headers, timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"No se pudo consultar el modelo: {exc}")


def _prompt(entrada: ExplicacionEntrada, pred: dict) -> str:
    return (
        f"Tienda {entrada.store}, ítem {entrada.item}. Ventas t-1={entrada.lag1}, "
        f"t-2={entrada.lag2}. El modelo predice '{pred['etiqueta']}' con "
        f"probabilidad {pred['probabilidad']}. Explica en 2-3 frases esta "
        "predicción para un planificador de reabastecimiento. No inventes cifras."
    )


SISTEMA = ("Eres un analista de demanda. Explicas predicciones de forma breve y "
           "clara en español. Toda respuesta es generada por IA.")


def _llamar_gemini(prompt: str) -> tuple[str, int, int]:
    """Llamada real a Gemini (API nativa). Lanza ErrorReintentable en 429."""
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "systemInstruction": {"parts": [{"text": SISTEMA}]},
        "generationConfig": {"maxOutputTokens": settings.max_tokens,
                             "temperature": settings.temperature},
    }
    r = httpx.post(f"{BASE}/models/{settings.gemini_model}:generateContent"
                   f"?key={settings.gemini_api_key}", json=body, timeout=60)
    if r.status_code == 429:
        raise ErrorReintentable("429 Too Many Requests")
    r.raise_for_status()
    d = r.json()
    partes = d["candidates"][0]["content"].get("parts", [])
    texto = "".join(p.get("text", "") for p in partes).strip()
    u = d.get("usageMetadata", {})
    return texto, int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0))


@retry(retry=retry_if_exception_type(ErrorReintentable),
       wait=wait_exponential(multiplier=1, min=1, max=20),
       stop=stop_after_attempt(settings.max_reintentos), reraise=True)
def generar_con_reintentos(prompt: str) -> tuple[str, int, int]:
    """Envuelve la llamada a Gemini con reintentos ante 429 (A.3)."""
    return _llamar_gemini(prompt)


def _generar(entrada: ExplicacionEntrada, pred: dict):
    t0 = time.perf_counter()
    prompt = _prompt(entrada, pred)
    ti = to = 0

    if settings.llm_mock or not settings.gemini_api_key:
        demo = (f"El modelo predice que las ventas del ítem {entrada.item} en la "
                f"tienda {entrada.store} "
                f"{'aumentarán' if pred['prediccion']==1 else 'no aumentarán'} "
                f"(prob. {pred['probabilidad']}). [IA]")
        texto = demo
        ti, to = len(prompt.split()), len(demo.split())
    else:
        texto, ti, to = generar_con_reintentos(prompt)

    for palabra in texto.split():
        yield palabra + " "

    latencia = round(time.perf_counter() - t0, 3)
    costo = _costo(ti, to)
    logger.info(json.dumps({"evento": "explicacion", "modelo": settings.gemini_model,
                            "prediccion": pred["etiqueta"], "tokens_entrada": ti,
                            "tokens_salida": to, "costo_usd": costo,
                            "latencia_s": latencia}, ensure_ascii=False))
    with _lock:
        _metricas["solicitudes"] += 1
        _metricas["latencia_total_ms"] += latencia * 1000
        _metricas["tokens_entrada"] += ti
        _metricas["tokens_salida"] += to
        _metricas["costo_total_usd"] += costo


@app.get("/health")
def health():
    modo = "gemini" if (settings.gemini_api_key and not settings.llm_mock) else "mock"
    return {"estado": "ok", "modo": modo}


@app.get("/metrics")
def metrics():
    with _lock:
        n = _metricas["solicitudes"]
        prom = (_metricas["latencia_total_ms"] / n) if n else 0.0
        return {"solicitudes": n, "errores": _metricas["errores"],
                "latencia_promedio_ms": round(prom, 2),
                "tokens_entrada_total": _metricas["tokens_entrada"],
                "tokens_salida_total": _metricas["tokens_salida"],
                "costo_total_usd": round(_metricas["costo_total_usd"], 6)}


@app.post("/explain")
def explain(entrada: ExplicacionEntrada):
    pred = _obtener_prediccion(entrada)
    return StreamingResponse(_generar(entrada, pred), media_type="text/plain")
