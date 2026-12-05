"""
Prepara el archivo de datos de prueba que se sube al bucket (se ejecuta una sola vez).

Descarga el conjunto de prueba oficial de MNIST (10.000 imágenes) desde el espejo
público de Google y lo guarda como un único archivo comprimido .npz:

    imagenes  uint8 (10000, 28, 28)   píxeles 0-255
    etiquetas uint8 (10000,)          dígito real (0-9)

Uso:
    python scripts/preparar_datos_prueba.py salida/mnist_test.npz
    az storage blob upload --account-name <cuenta> --container-name mlops \
        --name datos/mnist_test.npz --file salida/mnist_test.npz --auth-mode login

(infra/setup_azure.sh hace estos dos pasos automáticamente.)

Los datos NO se versionan en el repositorio: la etapa test los descarga del bucket.
"""

import gzip
import sys
import urllib.request
from pathlib import Path

import numpy as np

ESPEJO = "https://storage.googleapis.com/cvdf-datasets/mnist/"


def descargar(nombre: str) -> bytes:
    with urllib.request.urlopen(ESPEJO + nombre, timeout=60) as r:
        return gzip.decompress(r.read())


def main(destino: str) -> None:
    imagenes = np.frombuffer(descargar("t10k-images-idx3-ubyte.gz"), np.uint8, offset=16).reshape(-1, 28, 28)
    etiquetas = np.frombuffer(descargar("t10k-labels-idx1-ubyte.gz"), np.uint8, offset=8)
    assert len(imagenes) == len(etiquetas) == 10_000, "El conjunto de prueba de MNIST debe tener 10.000 imágenes"
    Path(destino).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destino, imagenes=imagenes, etiquetas=etiquetas)
    print(f"Guardado {destino}: {imagenes.shape} imágenes, distribución {np.bincount(etiquetas).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "mnist_test.npz")
