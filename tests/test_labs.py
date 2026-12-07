"""B.11 - Pruebas de los laboratorios (atención y LoRA)."""
from __future__ import annotations

import numpy as np

from labs.atencion import atencion, softmax
from labs.lora import memoria_pesos_gb, params_capa_completa, params_lora


def test_pesos_atencion_suman_uno():
    """Cada fila de la matriz de pesos de atención suma 1."""
    rng = np.random.default_rng(0)
    Q, K, V = rng.normal(size=(4, 8)), rng.normal(size=(4, 8)), rng.normal(size=(4, 5))
    _, pesos = atencion(Q, K, V)
    assert np.allclose(pesos.sum(axis=-1), 1.0)


def test_mascara_causal_bloquea_futuro():
    """Con máscara causal, una posición no atiende a posiciones futuras."""
    rng = np.random.default_rng(1)
    Q = K = rng.normal(size=(5, 8))
    V = rng.normal(size=(5, 4))
    _, pesos = atencion(Q, K, V, causal=True)
    # La parte triangular superior (futuro) debe ser 0.
    futuro = np.triu(pesos, k=1)
    assert np.allclose(futuro, 0.0)


def test_softmax_normaliza():
    x = np.array([[1.0, 2.0, 3.0]])
    s = softmax(x)
    assert np.allclose(s.sum(), 1.0)


def test_lora_tiene_menos_parametros():
    """LoRA entrena muchos menos parámetros que el ajuste completo."""
    d = 4096
    for r in (4, 8, 16):
        assert params_lora(d, d, r) < params_capa_completa(d, d)


def test_memoria_4bit_menor_que_fp16():
    n = 7_000_000_000
    assert memoria_pesos_gb(n, 4) < memoria_pesos_gb(n, 16)
