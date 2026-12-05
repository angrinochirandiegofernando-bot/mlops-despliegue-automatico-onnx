"""
Evalúa el modelo descargado con los datos de prueba y escribe un reporte en Markdown.

En GitHub Actions el reporte se agrega al resumen del job (GITHUB_STEP_SUMMARY),
para ver las métricas del modelo nuevo sin abrir los registros.

Uso:
    python scripts/evaluar_modelo.py >> "$GITHUB_STEP_SUMMARY"
"""

import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from app.config import leer_archivo_env  # noqa: E402
from app.modelo import ModeloONNX  # noqa: E402


def main() -> None:
    cfg = leer_archivo_env(RAIZ / "config" / "modelo.env")
    datos = np.load(RAIZ / "artefactos" / "datos_prueba.npz")
    x, y = datos["imagenes"], datos["etiquetas"]
    modelo = ModeloONNX(RAIZ / "artefactos" / "modelo.onnx")

    inicio = time.perf_counter()
    pred = modelo.predecir_lote(x).argmax(axis=1)
    ms = (time.perf_counter() - inicio) / len(x) * 1000
    acc = float((pred == y).mean())
    minima, ref, tol = (float(cfg[k]) for k in ("ACCURACY_MINIMA", "ACCURACY_REFERENCIA", "TOLERANCIA_ACCURACY"))

    print(f"## Evaluación del modelo `{cfg['MODELO_NOMBRE']}` v{cfg['MODELO_VERSION']}\n")
    print("| Métrica | Valor | Criterio | Resultado |")
    print("|---|---|---|---|")
    print(f"| Accuracy ({len(y):,} imágenes) | {acc:.4f} | ≥ {minima} | {'✅' if acc >= minima else '❌'} |")
    print(f"| Cambio frente a referencia ({ref}) | {acc - ref:+.4f} | ≤ ±{tol} | "
          f"{'✅' if abs(acc - ref) <= tol else '❌'} |")
    print(f"| Latencia media por imagen | {ms:.3f} ms | informativo | — |\n")
    print("**Recall por dígito:** " + " · ".join(
        f"{d}: {float((pred[y == d] == d).mean()):.3f}" for d in range(10)))


if __name__ == "__main__":
    main()
