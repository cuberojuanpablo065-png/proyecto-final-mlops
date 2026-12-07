"""B.5 - Indexación del RAG: fragmenta los documentos, calcula embeddings con
Gemini y guarda un índice vectorial (rag/index.json).

    python -m rag.indexar
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

from rag.llm import embed

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "rag" / "docs"
INDICE = RAIZ / "rag" / "index.json"
CFG = RAIZ / "config" / "rag.yaml"


def fragmentar(texto: str, tamano: int, solapamiento: int) -> list[str]:
    """Divide el texto en fragmentos con solapamiento."""
    texto = texto.strip()
    if len(texto) <= tamano:
        return [texto]
    trozos, i = [], 0
    while i < len(texto):
        trozos.append(texto[i:i + tamano])
        i += tamano - solapamiento
    return trozos


def main() -> int:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    tam = cfg["chunking"]["tamano_chars"]
    sol = cfg["chunking"]["solapamiento_chars"]

    entradas = []
    for archivo in sorted(DOCS.glob("*")):
        if archivo.suffix.lower() not in (".md", ".txt"):
            continue
        for frag in fragmentar(archivo.read_text(encoding="utf-8"), tam, sol):
            if frag.strip():
                vector = embed(frag)
                entradas.append({"fuente": archivo.name, "texto": frag, "vector": vector})
                print(f"[indexar] {archivo.name}: fragmento ({len(frag)} chars, dim={len(vector)})")

    INDICE.write_text(json.dumps(entradas, ensure_ascii=False), encoding="utf-8")
    print(f"[indexar] {len(entradas)} fragmentos indexados -> {INDICE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
