"""
Fixtures compartidas por las pruebas.

Las pruebas usan los artefactos descargados del bucket por
scripts/descargar_artefactos.sh (artefactos/modelo.onnx y artefactos/datos_prueba.npz).
Si no existen, las pruebas fallan con un mensaje claro: el pipeline nunca debe
desplegar un modelo que no se pudo probar.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from app.config import leer_archivo_env  # noqa: E402
from app.modelo import ModeloONNX  # noqa: E402

RUTA_MODELO = RAIZ / "artefactos" / "modelo.onnx"
RUTA_DATOS = RAIZ / "artefactos" / "datos_prueba.npz"


def _exigir(ruta: Path) -> None:
    if not ruta.exists():
        pytest.fail(f"Falta {ruta.relative_to(RAIZ)}. Ejecute: bash scripts/descargar_artefactos.sh")


@pytest.fixture(scope="session")
def config_modelo() -> dict:
    return leer_archivo_env(RAIZ / "config" / "modelo.env")


@pytest.fixture(scope="session")
def modelo() -> ModeloONNX:
    _exigir(RUTA_MODELO)
    return ModeloONNX(RUTA_MODELO)


@pytest.fixture(scope="session")
def datos_prueba():
    _exigir(RUTA_DATOS)
    datos = np.load(RUTA_DATOS)
    return datos["imagenes"], datos["etiquetas"]
