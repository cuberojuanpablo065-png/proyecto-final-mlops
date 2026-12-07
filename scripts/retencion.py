"""B.13 - Purga de registros por retención (usado por el CronJob de Kubernetes).

Elimina de la base los registros más antiguos que el plazo indicado.

    python -m scripts.retencion --dias 90
"""
from __future__ import annotations

import argparse
import sys

from app import storage


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Purga por retención de datos")
    parser.add_argument("--dias", type=int, default=90)
    args = parser.parse_args(argv)
    storage.inicializar()
    n = storage.purgar_antiguos(args.dias)
    print(f"[retencion] Eliminados {n} registros con más de {args.dias} días.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
