"""B.10 - Servidor MCP (Model Context Protocol).

Expone herramientas de SOLO LECTURA sobre el sistema (no modifican datos ni
modelos). Se prueba con el MCP Inspector:

    npx @modelcontextprotocol/inspector python -m mcp_server.server

Requiere el SDK de MCP para Python:  pip install "mcp[cli]"

Herramientas:
  - obtener_info_modelo(): consulta /model-info del model-service.
  - predecir(store, item, lag1, lag2, lag3): consulta POST /predict.
  - consultar_documentos(pregunta): recuperación simple sobre los documentos
    del dominio en rag/docs/ (RAG básico por solapamiento de términos).
"""
from __future__ import annotations

import os
from pathlib import Path

import httpx
from mcp.server.fastmcp import FastMCP

MODEL_SERVICE_URL = os.environ.get("MODEL_SERVICE_URL", "http://localhost:8000")
API_KEY = os.environ.get("API_KEY", "")
DOCS_DIR = Path(__file__).resolve().parents[1] / "rag" / "docs"

mcp = FastMCP("demanda-mlops")


@mcp.tool()
def obtener_info_modelo() -> dict:
    """Devuelve la versión del modelo y sus métricas (GET /model-info)."""
    r = httpx.get(f"{MODEL_SERVICE_URL}/model-info", timeout=15)
    r.raise_for_status()
    return r.json()


@mcp.tool()
def predecir(store: int, item: int, lag1: float,
             lag2: float | None = None, lag3: float | None = None) -> dict:
    """Predice si las ventas del par (tienda, ítem) aumentarán el próximo período.

    Llama a POST /predict del model-service. store/item son los IDs; lag1..lag3
    son las ventas de los períodos anteriores (t-1, t-2, t-3).
    """
    cuerpo = {"store": store, "item": item, "lag1": lag1, "lag2": lag2, "lag3": lag3}
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    r = httpx.post(f"{MODEL_SERVICE_URL}/predict", json=cuerpo, headers=headers, timeout=15)
    r.raise_for_status()
    return r.json()


@mcp.tool()
def consultar_documentos(pregunta: str, k: int = 3) -> dict:
    """Responde con los fragmentos más relevantes de los documentos del dominio.

    Recuperación simple por solapamiento de términos sobre los archivos .md/.txt
    en rag/docs/. Devuelve los fragmentos y sus fuentes (el LLM/cliente genera
    la respuesta citando estas fuentes). Si no hay documentos, lo indica.
    """
    if not DOCS_DIR.exists():
        return {"respuesta": "No hay documentos indexados en rag/docs/.", "fuentes": []}

    terminos = {t.lower() for t in pregunta.split() if len(t) > 3}
    puntuados = []
    for archivo in sorted(DOCS_DIR.glob("**/*")):
        if archivo.suffix.lower() not in (".md", ".txt"):
            continue
        texto = archivo.read_text(encoding="utf-8", errors="ignore")
        for parrafo in texto.split("\n\n"):
            palabras = {w.lower().strip(".,;:()") for w in parrafo.split()}
            solape = len(terminos & palabras)
            if solape:
                puntuados.append((solape, archivo.name, parrafo.strip()))

    puntuados.sort(key=lambda x: x[0], reverse=True)
    top = puntuados[:k]
    if not top:
        return {"respuesta": "La información no está en los documentos.", "fuentes": []}
    return {
        "fragmentos": [{"fuente": n, "texto": p} for _, n, p in top],
        "fuentes": sorted({n for _, n, _ in top}),
    }


if __name__ == "__main__":
    mcp.run()
