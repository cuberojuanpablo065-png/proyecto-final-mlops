"""Prueba del servicio LLM: reintentos ante error 429 (A.3).

Simula que la llamada a Gemini falla con un error reintentable (429) las
primeras veces y luego responde, y verifica que `generar_con_reintentos`
reintenta con backoff.
"""
from __future__ import annotations

from llm_service import main as llm


def test_reintenta_ante_429(monkeypatch):
    llamadas = {"n": 0}

    def fake(prompt):
        llamadas["n"] += 1
        if llamadas["n"] < 3:
            raise llm.ErrorReintentable("429 Too Many Requests")
        return ("respuesta ok", 10, 5)

    monkeypatch.setattr(llm, "_llamar_gemini", fake)
    # Evita esperas largas entre reintentos durante la prueba.
    monkeypatch.setattr(llm.generar_con_reintentos.retry, "wait", lambda *a, **k: 0)

    texto, ti, to = llm.generar_con_reintentos("hola")
    assert texto == "respuesta ok"
    assert llamadas["n"] == 3        # falló 2 veces y tuvo éxito a la 3a
