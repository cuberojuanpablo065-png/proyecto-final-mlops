"""B.13 - Pruebas de anonimización de datos personales."""
from __future__ import annotations

from rag.privacidad import anonimizar, detectar_datos_personales


def test_anonimiza_correo():
    t = "Escríbeme a juan.perez@gmail.com por favor"
    assert "[CORREO]" in anonimizar(t)
    assert "@gmail.com" not in anonimizar(t)


def test_anonimiza_telefono_cr():
    t = "Mi teléfono es 8888-7777"
    assert "[TELEFONO]" in anonimizar(t)


def test_anonimiza_cedula_cr():
    t = "Mi cédula es 1-2345-6789"
    assert "[CEDULA]" in anonimizar(t)
    assert "2345" not in anonimizar(t)


def test_anonimiza_nombre_con_titulo():
    t = "Atendió la Sra. María Rodríguez ayer"
    salida = anonimizar(t)
    assert "[NOMBRE]" in salida
    assert "María" not in salida


def test_detecta_datos_personales():
    assert detectar_datos_personales("correo: a@b.com") is True
    assert detectar_datos_personales("ventas de la tienda 3 subieron") is False


def test_texto_sin_pii_no_cambia():
    t = "La demanda del item 5 en la tienda 2 aumentó el mes pasado"
    assert anonimizar(t) == t
