"""
Conversión de las entradas del usuario al formato que espera el modelo.

Se aceptan dos formas de entrada:
  1. Una lista de 784 píxeles (28 x 28) con valores entre 0 y 255.
  2. Una imagen (PNG/JPG) en base64, por ejemplo el dígito dibujado en la web.

Para que un dígito dibujado a mano se parezca a los de MNIST, se aplica el mismo
proceso con el que se creó ese dataset: recortar el trazo, escalarlo a una caja
de 20 x 20 y centrarlo por su centro de masa dentro de una imagen de 28 x 28.
"""

import base64
import binascii
import io

import numpy as np
from PIL import Image, UnidentifiedImageError


class EntradaInvalida(ValueError):
    """Error de validación de la entrada del usuario."""


def desde_pixeles(pixeles: list) -> np.ndarray:
    arreglo = np.asarray(pixeles, dtype=np.float32)
    if arreglo.size != 784:
        raise EntradaInvalida(f"Se esperaban 784 píxeles (28 x 28) y se recibieron {arreglo.size}")
    if not np.all(np.isfinite(arreglo)) or arreglo.min() < 0 or arreglo.max() > 255:
        raise EntradaInvalida("Los píxeles deben ser números entre 0 y 255")
    return arreglo.reshape(28, 28)


def desde_base64(texto: str) -> np.ndarray:
    if "," in texto[:100]:              # quita el prefijo "data:image/png;base64,"
        texto = texto.split(",", 1)[1]
    try:
        imagen = Image.open(io.BytesIO(base64.b64decode(texto, validate=True)))
        imagen.load()
    except (binascii.Error, UnidentifiedImageError, OSError) as exc:
        raise EntradaInvalida("La imagen no es un PNG/JPG válido en base64") from exc
    return normalizar_imagen(imagen)


def normalizar_imagen(imagen: Image.Image) -> np.ndarray:
    """Convierte cualquier imagen de un dígito en un arreglo 28 x 28 estilo MNIST."""
    if imagen.mode in ("RGBA", "LA"):   # las zonas transparentes se tratan como fondo
        fondo = Image.new("RGBA", imagen.size, (0, 0, 0, 255))
        imagen = Image.alpha_composite(fondo, imagen.convert("RGBA"))
    gris = np.asarray(imagen.convert("L"), dtype=np.float32)

    # MNIST es trazo blanco sobre fondo negro: si el fondo es claro, se invierte.
    if np.median(gris) > 127:
        gris = 255 - gris

    filas, columnas = np.where(gris > 30)
    if filas.size == 0:
        raise EntradaInvalida("La imagen está vacía: dibuje o cargue un dígito")

    # 1) Recortar el trazo y escalarlo para que su lado mayor mida 20 px
    recorte = gris[filas.min():filas.max() + 1, columnas.min():columnas.max() + 1]
    alto, ancho = recorte.shape
    escala = 20.0 / max(alto, ancho)
    nuevo = (max(1, round(ancho * escala)), max(1, round(alto * escala)))
    trazo = np.asarray(Image.fromarray(recorte.astype(np.uint8)).resize(nuevo, Image.LANCZOS),
                       dtype=np.float32)

    # 2) Pegarlo en un lienzo de 28 x 28 de forma que su centro de masa quede en el centro
    lienzo = np.zeros((28, 28), dtype=np.float32)
    total = trazo.sum()
    yy, xx = np.indices(trazo.shape)
    cy, cx = (yy * trazo).sum() / total, (xx * trazo).sum() / total
    y0 = int(np.clip(round(14 - cy), 0, 28 - trazo.shape[0]))
    x0 = int(np.clip(round(14 - cx), 0, 28 - trazo.shape[1]))
    lienzo[y0:y0 + trazo.shape[0], x0:x0 + trazo.shape[1]] = trazo
    return np.clip(lienzo, 0, 255)
