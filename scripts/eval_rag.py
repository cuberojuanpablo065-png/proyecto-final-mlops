"""B.7/B.8 - Evaluación del asistente RAG.

Corre las preguntas de eval/preguntas.jsonl contra la recuperación de
documentos y mide, para cada pregunta: si recuperó el documento correcto, si
el asistente se abstuvo cuando debía (preguntas sin respuesta en los docs) y la
latencia. Compara DOS configuraciones de recuperación (k=1 vs k=3) y guarda un
CSV. La generación con el LLM (zero-shot vs few-shot) usa el servicio A.3; aquí
se evalúa la parte de recuperación, que es la que determina la calidad del RAG.

    python -m scripts.eval_rag
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
DOCS = RAIZ / "rag" / "docs"
PREGUNTAS = RAIZ / "eval" / "preguntas.jsonl"
UMBRAL_ABSTENCION = 2   # nº mínimo de términos solapados para "tener respuesta"


def recuperar(pregunta: str, k: int):
    terminos = {t.lower().strip("¿?.,") for t in pregunta.split() if len(t) > 3}
    puntuados = []
    for archivo in sorted(DOCS.glob("*")):
        if archivo.suffix.lower() not in (".md", ".txt"):
            continue
        texto = archivo.read_text(encoding="utf-8", errors="ignore")
        palabras = {w.lower().strip(".,;:()") for w in texto.split()}
        solape = len(terminos & palabras)
        if solape:
            puntuados.append((solape, archivo.name))
    puntuados.sort(reverse=True)
    return puntuados[:k]


def main() -> int:
    if not PREGUNTAS.exists():
        print("No existe eval/preguntas.jsonl")
        return 1
    preguntas = [json.loads(ln) for ln in PREGUNTAS.read_text(encoding="utf-8").splitlines() if ln.strip()]

    filas = []
    for cfg_k in (1, 3):
        aciertos_doc = abst_ok = 0
        for q in preguntas:
            t0 = time.perf_counter()
            top = recuperar(q["pregunta"], cfg_k)
            lat = round((time.perf_counter() - t0) * 1000, 2)
            docs = [n for _, n in top]
            mejor_solape = top[0][0] if top else 0

            if q["en_documentos"]:
                doc_ok = q["doc_esperado"] in docs
                aciertos_doc += int(doc_ok)
                se_abstuvo = mejor_solape < UMBRAL_ABSTENCION
            else:
                # Debe abstenerse: idealmente no recupera nada relevante.
                doc_ok = None
                se_abstuvo = mejor_solape < UMBRAL_ABSTENCION
                abst_ok += int(se_abstuvo)

            filas.append({
                "config": f"k={cfg_k}", "pregunta": q["pregunta"][:50],
                "en_docs": q["en_documentos"], "doc_correcto": doc_ok,
                "se_abstuvo": se_abstuvo, "latencia_ms": lat,
            })

        con_resp = [q for q in preguntas if q["en_documentos"]]
        sin_resp = [q for q in preguntas if not q["en_documentos"]]
        print(f"[eval] config k={cfg_k}: "
              f"recuperacion_correcta={aciertos_doc}/{len(con_resp)}  "
              f"abstencion_correcta={abst_ok}/{len(sin_resp)}")

    out = RAIZ / "reports" / "eval_rag.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    print(f"[eval] Guardado: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
