"""Cliente de Gemini (API nativa) para generación y embeddings.

Se usa la API nativa de Google Generative Language (la key va como parámetro
`key=`), porque el endpoint compatible con OpenAI no está disponible para esta
cuenta. La key se lee de la variable de entorno GEMINI_API_KEY (nunca en código).
"""
from __future__ import annotations

import os
import time

import httpx

BASE = "https://generativelanguage.googleapis.com/v1beta"


def _post_retry(url, body, intentos=6):
    for i in range(intentos):
        r = httpx.post(url, json=body, timeout=60)
        if r.status_code == 429:
            time.sleep(6 * (i + 1))
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r

MODELO_GEN = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MODELO_EMB = os.getenv("GEMINI_EMB_MODEL", "gemini-embedding-001")


def _key() -> str:
    k = os.getenv("GEMINI_API_KEY")
    if not k:
        raise RuntimeError("Falta la variable de entorno GEMINI_API_KEY")
    return k


def generar(prompt: str, system: str | None = None,
            max_tokens: int = 400, temperatura: float = 0.3) -> tuple[str, int, int]:
    """Genera texto con Gemini. Devuelve (texto, tokens_entrada, tokens_salida)."""
    body: dict = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperatura},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    r = _post_retry(f"{BASE}/models/{MODELO_GEN}:generateContent?key={_key()}", body)
    d = r.json()
    partes = d["candidates"][0]["content"].get("parts", [])
    texto = "".join(p.get("text", "") for p in partes).strip()
    u = d.get("usageMetadata", {})
    return texto, int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0))


def embed(texto: str) -> list[float]:
    """Devuelve el vector de embedding de un texto."""
    body = {"content": {"parts": [{"text": texto}]}}
    r = _post_retry(f"{BASE}/models/{MODELO_EMB}:embedContent?key={_key()}", body)
    return r.json()["embedding"]["values"]
