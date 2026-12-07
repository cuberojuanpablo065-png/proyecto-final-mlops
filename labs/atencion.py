"""B.11 - Laboratorio: atención escalada por producto punto (scaled dot-product
attention) implementada con NumPy, con máscara causal opcional.

attention(Q, K, V) = softmax( (Q Kᵀ) / sqrt(d_k) + mask ) V

La máscara causal impide que una posición atienda a posiciones futuras
(se suma -inf en la parte triangular superior antes del softmax).
"""
from __future__ import annotations

import numpy as np


def softmax(x: np.ndarray, eje: int = -1) -> np.ndarray:
    """Softmax numéricamente estable a lo largo de un eje."""
    x = x - np.max(x, axis=eje, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=eje, keepdims=True)


def mascara_causal(n: int) -> np.ndarray:
    """Matriz (n, n) con 0 en la diagonal y bajo ella, -inf por encima."""
    m = np.zeros((n, n), dtype=float)
    idx = np.triu_indices(n, k=1)      # parte triangular superior (futuro)
    m[idx] = -np.inf
    return m


def atencion(Q: np.ndarray, K: np.ndarray, V: np.ndarray,
             causal: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Atención escalada por producto punto.

    Q: (n_q, d_k), K: (n_k, d_k), V: (n_k, d_v).
    Devuelve (salida (n_q, d_v), pesos (n_q, n_k)).
    """
    d_k = Q.shape[-1]
    puntajes = Q @ K.T / np.sqrt(d_k)
    if causal:
        assert Q.shape[0] == K.shape[0], "la máscara causal requiere n_q == n_k"
        puntajes = puntajes + mascara_causal(Q.shape[0])
    pesos = softmax(puntajes, eje=-1)
    salida = pesos @ V
    return salida, pesos
