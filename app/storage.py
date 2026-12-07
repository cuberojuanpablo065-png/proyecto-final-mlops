"""Registro de predicciones y feedback en SQLite.

Cada predicción se guarda con su fecha, la versión del modelo, la entrada y
el resultado. También se guarda el feedback del usuario (B.9) y se soportan
la supresión por identificador (B.13) y la purga por retención (B.13).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .settings import settings

_SQL_CREAR = """
CREATE TABLE IF NOT EXISTS predicciones (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha_utc     TEXT NOT NULL,
    modelo_version TEXT,
    store         INTEGER,
    item          INTEGER,
    entrada_json  TEXT NOT NULL,
    prediccion    INTEGER NOT NULL,
    probabilidad  REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS feedback (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha_utc TEXT NOT NULL,
    util      INTEGER NOT NULL,
    comentario TEXT
);
CREATE TABLE IF NOT EXISTS auditoria (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    fecha_utc TEXT NOT NULL,
    accion    TEXT NOT NULL,
    detalle   TEXT
);
"""


def _conectar() -> sqlite3.Connection:
    ruta = Path(settings.db_path)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(ruta))


def inicializar() -> None:
    with _conectar() as con:
        con.executescript(_SQL_CREAR)


def guardar_prediccion(entrada: dict, prediccion: int, probabilidad: float,
                       modelo_version: str | None) -> None:
    with _conectar() as con:
        con.execute(
            "INSERT INTO predicciones "
            "(fecha_utc, modelo_version, store, item, entrada_json, prediccion, probabilidad) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                datetime.now(timezone.utc).isoformat(),
                modelo_version,
                entrada.get("store"),
                entrada.get("item"),
                json.dumps(entrada, ensure_ascii=False, default=str),
                int(prediccion),
                float(probabilidad),
            ),
        )


def guardar_feedback(util: bool, comentario: str | None) -> None:
    with _conectar() as con:
        con.execute(
            "INSERT INTO feedback (fecha_utc, util, comentario) VALUES (?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(), 1 if util else 0, comentario),
        )


def tasa_respuestas_utiles() -> float:
    with _conectar() as con:
        cur = con.execute("SELECT AVG(util) FROM feedback")
        val = cur.fetchone()[0]
        return round(float(val), 4) if val is not None else 0.0


def _auditar(con, accion: str, detalle: str) -> None:
    con.execute(
        "INSERT INTO auditoria (fecha_utc, accion, detalle) VALUES (?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(), accion, detalle),
    )


def suprimir_por_store(store: int) -> int:
    """B.13 - Elimina los registros de un identificador (store) y lo audita."""
    with _conectar() as con:
        cur = con.execute("DELETE FROM predicciones WHERE store = ?", (store,))
        n = cur.rowcount
        _auditar(con, "supresion", f"store={store} filas_eliminadas={n}")
        return n


def purgar_antiguos(dias: int) -> int:
    """B.13 - Elimina registros más antiguos que `dias` (retención) y lo audita."""
    limite = (datetime.now(timezone.utc) - timedelta(days=dias)).isoformat()
    with _conectar() as con:
        cur = con.execute("DELETE FROM predicciones WHERE fecha_utc < ?", (limite,))
        n = cur.rowcount
        _auditar(con, "retencion", f"dias={dias} filas_eliminadas={n}")
        return n


def contar() -> int:
    with _conectar() as con:
        return int(con.execute("SELECT COUNT(*) FROM predicciones").fetchone()[0])
