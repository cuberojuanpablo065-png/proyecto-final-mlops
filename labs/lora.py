"""B.11 - Laboratorio: conteo de parámetros LoRA y memoria de un LLM.

LoRA reemplaza la actualización de una capa lineal (d_out × d_in) por dos
matrices de bajo rango A (r × d_in) y B (d_out × r), entrenando solo
r·(d_in + d_out) parámetros en vez de d_in·d_out.
"""
from __future__ import annotations


def params_capa_completa(d_in: int, d_out: int) -> int:
    """Parámetros entrenables de una capa lineal con ajuste completo."""
    return d_in * d_out


def params_lora(d_in: int, d_out: int, r: int) -> int:
    """Parámetros entrenables con LoRA de rango r: r*(d_in + d_out)."""
    return r * (d_in + d_out)


def reduccion_lora(d_in: int, d_out: int, r: int) -> dict:
    """Compara ajuste completo vs LoRA para los rangos dados."""
    completo = params_capa_completa(d_in, d_out)
    lora = params_lora(d_in, d_out, r)
    return {
        "rango": r,
        "params_completo": completo,
        "params_lora": lora,
        "porcentaje_entrenable": round(100 * lora / completo, 4),
    }


def memoria_pesos_gb(n_params: int, bits: int) -> float:
    """Memoria (GiB) para n_params pesos a `bits` bits por parámetro."""
    bytes_total = n_params * bits / 8
    return round(bytes_total / (1024 ** 3), 3)


if __name__ == "__main__":
    # Capa típica de atención (d_model=4096).
    d = 4096
    print("LoRA sobre una capa lineal", f"{d}x{d}:")
    for r in (4, 8, 16):
        print(" ", reduccion_lora(d, d, r))

    # Memoria de un modelo de 7B en fp16 vs 4-bit (idea de QLoRA).
    n = 7_000_000_000
    print(f"Modelo 7B: fp16 = {memoria_pesos_gb(n, 16)} GiB, "
          f"4-bit = {memoria_pesos_gb(n, 4)} GiB")
