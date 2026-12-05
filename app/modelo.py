"""
Envoltura del modelo ONNX de MNIST (ONNX Model Zoo).

Contrato del modelo:
    entrada  "Input3"            float32 [1, 1, 28, 28], píxeles de 0 a 255,
                                  dígito blanco sobre fondo negro (como MNIST)
    salida   "Plus214_Output_0"  float32 [1, 10], puntajes (logits) por dígito
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort


class ModeloONNX:
    def __init__(self, ruta: Path):
        if not Path(ruta).exists():
            raise FileNotFoundError(
                f"No se encontró el modelo en {ruta}. "
                "Descárguelo del bucket con: bash scripts/descargar_artefactos.sh"
            )
        self.sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        self.nombre_entrada = self.sesion.get_inputs()[0].name
        self.forma_entrada = self.sesion.get_inputs()[0].shape

    def predecir_lote(self, imagenes: np.ndarray) -> np.ndarray:
        """Recibe imágenes (N, 28, 28) con valores 0-255 y devuelve logits (N, 10)."""
        x = np.asarray(imagenes, dtype=np.float32).reshape(-1, 1, 28, 28)
        # El modelo se exportó con lote fijo de 1: se predice imagen por imagen.
        return np.vstack([self.sesion.run(None, {self.nombre_entrada: x[i:i + 1]})[0]
                          for i in range(len(x))])

    def predecir(self, imagen: np.ndarray) -> dict:
        """Predice un solo dígito y devuelve la clase, la confianza y las probabilidades."""
        logits = self.predecir_lote(imagen)[0]
        probabilidades = _softmax(logits)
        clase = int(np.argmax(probabilidades))
        return {
            "prediccion": clase,
            "confianza": round(float(probabilidades[clase]), 4),
            "probabilidades": [round(float(p), 4) for p in probabilidades],
        }


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - np.max(logits))
    return e / e.sum()
