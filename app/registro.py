"""
Registro de predicciones en archivos de texto, uno por entorno, en Azure Blob Storage:

    https://<cuenta>.blob.core.windows.net/mlops/predicciones/predicciones_dev.txt
    https://<cuenta>.blob.core.windows.net/mlops/predicciones/predicciones_prod.txt

Cada llamada al endpoint agrega UNA línea al archivo de su entorno.

Se usa un "Append Blob": un tipo de blob de Azure diseñado para agregar bloques al
final de forma atómica. Aunque varias réplicas del contenedor escriban al mismo
tiempo, cada línea se agrega completa y no se pierde ninguna.

Sin conexión a Azure configurada (pruebas o ejecución local), se escribe en un archivo local.
"""

import logging
from pathlib import Path

log = logging.getLogger("registro")


class RegistroPredicciones:
    def __init__(self, entorno: str, conexion: str = "", contenedor: str = "mlops",
                 carpeta_local: Path | None = None):
        self.entorno = entorno
        self.nombre_archivo = f"predicciones_{entorno}.txt"
        self.carpeta_local = Path(carpeta_local or "predicciones_locales")
        self._blob = None
        if conexion:
            from azure.storage.blob import BlobServiceClient  # solo si se usa Azure
            servicio = BlobServiceClient.from_connection_string(conexion)
            self._blob = servicio.get_blob_client(contenedor, f"predicciones/{self.nombre_archivo}")

    @property
    def destino(self) -> str:
        return self._blob.url if self._blob is not None else str(self.carpeta_local / self.nombre_archivo)

    def registrar(self, linea: str) -> None:
        if self._blob is not None:
            self._agregar_en_blob((linea + "\n").encode("utf-8"))
        else:
            self.carpeta_local.mkdir(parents=True, exist_ok=True)
            with open(self.carpeta_local / self.nombre_archivo, "a", encoding="utf-8") as f:
                f.write(linea + "\n")

    def _agregar_en_blob(self, datos: bytes) -> None:
        from azure.core.exceptions import ResourceNotFoundError
        from azure.storage.blob import BlobType, ContentSettings
        try:
            self._blob.append_block(datos)            # caso normal: el archivo ya existe
        except ResourceNotFoundError:
            # Primera predicción del entorno: el SDK crea el Append Blob y agrega la línea.
            # (infra/setup_azure.sh crea ambos .txt vacíos, así que en la nube no ocurre.)
            self._blob.upload_blob(datos, blob_type=BlobType.APPENDBLOB, overwrite=False,
                                   content_settings=ContentSettings(content_type="text/plain; charset=utf-8"))
