"""B.7/B.8 - Evaluación del asistente RAG con LLM real.

Corre eval/preguntas.jsonl contra el asistente en DOS configuraciones
(zero-shot y few-shot) y mide, por pregunta: si recuperó/citó el documento
correcto, si la respuesta es correcta, si se abstuvo cuando debía, la latencia
y los tokens. Guarda un CSV y un resumen comparativo.

    python -m scripts.eval_rag        (requiere GEMINI_API_KEY y rag/index.json)
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

from rag.asistente import responder

RAIZ = Path(__file__).resolve().parents[1]
PREGUNTAS = RAIZ / "eval" / "preguntas.jsonl"


def _correcta(q: dict, res: dict) -> bool:
    if not q["en_documentos"]:
        return res["abstencion"] is True          # debía abstenerse
    if res["abstencion"]:
        return False
    # Cita el documento esperado y da una respuesta no vacía.
    cita_ok = q["doc_esperado"] in res["fuentes"]
    return cita_ok and len(res["respuesta"]) > 0


def main() -> int:
    preguntas = [json.loads(ln) for ln in PREGUNTAS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    filas, resumen = [], {}

    for few in (False, True):
        cfg = "few_shot" if few else "zero_shot"
        aciertos = abst_ok = 0
        sin_resp = [q for q in preguntas if not q["en_documentos"]]
        for q in preguntas:
            res = responder(q["pregunta"], few_shot=few)
            time.sleep(4)
            ok = _correcta(q, res)
            aciertos += int(ok)
            if not q["en_documentos"]:
                abst_ok += int(res["abstencion"])
            filas.append({
                "config": cfg, "pregunta": q["pregunta"][:45],
                "en_docs": q["en_documentos"], "correcta": ok,
                "abstencion": res["abstencion"], "fuentes": "|".join(res["fuentes"]),
                "latencia_ms": res["latencia_ms"],
                "tokens": res["tokens_entrada"] + res["tokens_salida"],
            })
        resumen[cfg] = {
            "correctas": f"{aciertos}/{len(preguntas)}",
            "abstencion_correcta": f"{abst_ok}/{len(sin_resp)}",
        }
        print(f"[eval] {cfg}: correctas={aciertos}/{len(preguntas)}  "
              f"abstencion={abst_ok}/{len(sin_resp)}")

    out = RAIZ / "reports" / "eval_rag.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)
    (RAIZ / "reports" / "eval_rag_resumen.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[eval] Guardado: {out} y reports/eval_rag_resumen.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
