"""B.13 - Detección y anonimización de datos personales.

Antes de enviar cualquier texto libre al LLM (p. ej. una pregunta del usuario
en el asistente RAG) se enmascaran datos personales: correos, teléfonos,
números de cédula (Costa Rica) y nombres introducidos con un título o fórmula
de presentación. Implementado con expresiones regulares (sin dependencias
externas) para que sea reproducible y fácil de probar.
"""
from __future__ import annotations

import re

# --- Patrones de datos personales ------------------------------------------
# Correo electrónico.
RE_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
# Teléfono de Costa Rica: 8 dígitos, con separador opcional (2222-3333, 88887777).
RE_TELEFONO = re.compile(r"\b(?:\+?506[-\s]?)?\d{4}[-\s]?\d{4}\b")
# Cédula física de Costa Rica: 9 dígitos (1-2345-6789 o 102345678).
RE_CEDULA = re.compile(r"\b\d[-\s]?\d{4}[-\s]?\d{4}\b")
# Nombre tras título o presentación (Sr./Sra./Dr./Don/Doña, "me llamo", "soy").
RE_NOMBRE = re.compile(
    r"\b(?:Sr\.?|Sra\.?|Srta\.?|Dr\.?|Dra\.?|Don|Doña|me llamo|soy)\s+"
    r"([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)?)"
)

REEMPLAZOS = [
    (RE_EMAIL, "[CORREO]"),
    (RE_CEDULA, "[CEDULA]"),      # antes que teléfono (9 dígitos vs 8)
    (RE_TELEFONO, "[TELEFONO]"),
]


def detectar_datos_personales(texto: str) -> bool:
    """Devuelve True si el texto contiene datos personales reconocibles."""
    return anonimizar(texto) != texto


def anonimizar(texto: str) -> str:
    """Reemplaza datos personales por marcadores. No modifica el resto."""
    if not texto:
        return texto
    resultado = texto
    # Nombres con título/presentación: conserva el título, enmascara el nombre.
    resultado = RE_NOMBRE.sub(lambda m: m.group(0).replace(m.group(1), "[NOMBRE]"), resultado)
    for patron, marca in REEMPLAZOS:
        resultado = patron.sub(marca, resultado)
    return resultado
