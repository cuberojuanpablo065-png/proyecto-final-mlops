"""B.6 - Asistente RAG: recupera fragmentos por similitud coseno y genera la
respuesta con Gemini, citando fuentes y absteniéndose si no hay información.

    from rag.asistente import responder
    responder("¿Qué es CPFR?", few_shot=True)
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import yaml

from rag.llm import embed, generar
from rag.seguridad import PROMPT_SISTEMA, envolver_contexto

RAIZ = Path(__file__).resolve().parents[1]
INDICE = RAIZ / "rag" / "index.json"
CFG = RAIZ / "config" / "rag.yaml"
SISTEMA = RAIZ / "rag" / "prompts" / "sistema.txt"
FEWSHOT = RAIZ / "rag" / "prompts" / "fewshot.json"


def _cos(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return num / (na * nb) if na and nb else 0.0


def _cargar_indice() -> list[dict]:
    if not INDICE.exists():
        raise FileNotFoundError("No existe rag/index.json. Ejecute: python -m rag.indexar")
    return json.loads(INDICE.read_text(encoding="utf-8"))


def _sistema() -> str:
    if SISTEMA.exists():
        return SISTEMA.read_text(encoding="utf-8")
    return PROMPT_SISTEMA


def _bloque_fewshot() -> str:
    if not FEWSHOT.exists():
        return ""
    ejemplos = json.loads(FEWSHOT.read_text(encoding="utf-8"))
    partes = ["Ejemplos:"]
    for e in ejemplos:
        partes.append(f"Pregunta: {e['pregunta']}\nRespuesta: {e['respuesta']}")
    return "\n".join(partes) + "\n\n"


def responder(pregunta: str, k: int | None = None, few_shot: bool = True) -> dict:
    """Responde una pregunta con RAG. Devuelve respuesta, fuentes y metadatos."""
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    k = k or cfg["recuperacion"]["k"]
    umbral = cfg["recuperacion"]["umbral_similitud"]

    t0 = time.perf_counter()
    indice = _cargar_indice()
    q_vec = embed(pregunta)
    puntuados = sorted(
        ((_cos(q_vec, e["vector"]), e) for e in indice),
        key=lambda x: x[0], reverse=True,
    )
    top = [(s, e) for s, e in puntuados[:k]]
    mejor_sim = top[0][0] if top else 0.0

    # Abstención: si nada supera el umbral de similitud, no se llama al LLM.
    if mejor_sim < umbral:
        return {
            "respuesta": "No tengo esa información en los documentos.",
            "fuentes": [], "abstencion": True, "generado_por_ia": True,
            "similitud_max": round(mejor_sim, 3),
            "latencia_ms": round((time.perf_counter() - t0) * 1000, 1),
            "tokens_entrada": 0, "tokens_salida": 0,
        }

    fragmentos = [e["texto"] for _, e in top]
    fuentes = sorted({e["fuente"] for _, e in top})
    contexto = envolver_contexto(fragmentos)
    fewshot = _bloque_fewshot() if few_shot else ""
    prompt = f"{fewshot}{contexto}\n\nPregunta: {pregunta}\nRespuesta:"

    texto, t_in, t_out = generar(prompt, system=_sistema())
    return {
        "respuesta": texto,
        "fuentes": fuentes,
        "abstencion": False,
        "generado_por_ia": True,
        "similitud_max": round(mejor_sim, 3),
        "latencia_ms": round((time.perf_counter() - t0) * 1000, 1),
        "tokens_entrada": t_in, "tokens_salida": t_out,
    }
