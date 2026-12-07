"""Esquemas de entrada y salida de la API (validación con Pydantic).

El cliente envía las características históricas de una serie (tienda × ítem)
y la API responde si el próximo período aumenta. Las variables derivadas
(delta_prev, pct_prev) las calcula el servidor a partir de los rezagos.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

# Tamaño máximo de un lote (defensa contra cargas abusivas, A.7).
MAX_LOTE = 500


class RegistroEntrada(BaseModel):
    """Una fila a predecir (una serie tienda × ítem con su historia reciente)."""
    # extra="forbid": rechaza campos desconocidos en la entrada.
    model_config = ConfigDict(extra="forbid")

    store: int = Field(..., ge=1, examples=[1], description="ID de la tienda")
    item: int = Field(..., ge=1, examples=[1], description="ID del ítem/producto")
    lag1: float = Field(..., gt=0, description="Ventas del período anterior (t-1)")
    lag2: float | None = Field(None, ge=0, description="Ventas en t-2")
    lag3: float | None = Field(None, ge=0, description="Ventas en t-3")


class LoteEntrada(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Límite de tamaño del lote directamente en el esquema (A.7).
    registros: list[RegistroEntrada] = Field(..., min_length=1, max_length=MAX_LOTE)


class Prediccion(BaseModel):
    prediccion: int = Field(..., description="1 = sube, 0 = no sube")
    etiqueta: str = Field(..., description="'sube' o 'no sube'")
    probabilidad: float = Field(..., description="Probabilidad de la clase 'sube'")
    generado_por_ia: bool = Field(True, description="La predicción la genera un modelo de IA (B.12)")


class RespuestaLote(BaseModel):
    predicciones: list[Prediccion]


class InfoModelo(BaseModel):
    modelo: str
    version_datos: str | None = None
    metrica_principal: str | None = None
    metricas: dict | None = None


class Salud(BaseModel):
    estado: str
    modelo_cargado: bool


class Metricas(BaseModel):
    """A.6 - Métricas operativas del servicio."""
    solicitudes: int
    errores: int
    latencia_promedio_ms: float
    distribucion_predicciones: dict
