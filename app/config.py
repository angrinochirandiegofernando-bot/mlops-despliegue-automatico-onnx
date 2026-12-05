"""
Configuración de la aplicación, leída de variables de entorno.

En Azure Container Apps, el workflow de GitHub Actions define estas variables al
desplegar cada aplicación (dev o prod). En local se usan los valores por defecto.
"""

import os
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Configuracion:
    entorno: str              # dev, prod o local
    modelo_path: Path         # ruta del archivo .onnx dentro del contenedor
    modelo_nombre: str        # por ejemplo mnist-8
    modelo_version: str       # por ejemplo 1.0.0
    conexion_storage: str     # cadena de conexión de Azure Storage (vacía = archivo local)
    contenedor_storage: str   # contenedor de blobs donde van los .txt
    carpeta_local: Path       # carpeta para los .txt cuando no hay Azure


def cargar_configuracion() -> Configuracion:
    return Configuracion(
        entorno=os.getenv("ENTORNO", "local"),
        modelo_path=Path(os.getenv("MODELO_PATH", RAIZ / "artefactos" / "modelo.onnx")),
        modelo_nombre=os.getenv("MODELO_NOMBRE", "desconocido"),
        modelo_version=os.getenv("MODELO_VERSION", "0.0.0"),
        conexion_storage=os.getenv("AZURE_STORAGE_CONNECTION_STRING", ""),
        contenedor_storage=os.getenv("CONTENEDOR_STORAGE", "mlops"),
        carpeta_local=Path(os.getenv("CARPETA_PREDICCIONES_LOCAL", RAIZ / "predicciones_locales")),
    )


def leer_archivo_env(ruta: Path) -> dict[str, str]:
    """Lee un archivo KEY=VALOR (como config/modelo.env) ignorando comentarios."""
    valores = {}
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        linea = linea.strip()
        if linea and not linea.startswith("#") and "=" in linea:
            clave, valor = linea.split("=", 1)
            valores[clave.strip()] = valor.strip()
    return valores
