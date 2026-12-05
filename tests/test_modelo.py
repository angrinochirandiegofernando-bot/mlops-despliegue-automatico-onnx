"""
Pruebas unitarias del modelo ONNX (etapa test del pipeline).

Las dos pruebas que exige el enunciado son:
  1. test_modelo_responde_con_entrada_definida
  2. test_accuracy_no_es_menor_al_umbral  y  test_accuracy_sin_cambio_significativo
"""

import time

import numpy as np


# --------------------------------------------------------------------------
# 1. El modelo responde con datos de entrada definidos
# --------------------------------------------------------------------------
def test_modelo_responde_con_entrada_definida(modelo, datos_prueba):
    imagenes, etiquetas = datos_prueba
    # Entradas definidas: las 5 primeras imágenes del conjunto de prueba (dígitos 7, 2, 1, 0, 4)
    entrada = imagenes[:5]
    logits = modelo.predecir_lote(entrada)

    assert logits.shape == (5, 10), "Debe devolver 10 puntajes (uno por dígito) por imagen"
    assert np.all(np.isfinite(logits)), "La salida no debe contener NaN ni infinitos"
    assert logits.argmax(axis=1).tolist() == etiquetas[:5].tolist() == [7, 2, 1, 0, 4]


def test_modelo_responde_con_imagen_en_blanco(modelo):
    # Una imagen vacía es una entrada válida: el modelo debe responder sin fallar.
    resultado = modelo.predecir(np.zeros((28, 28), dtype=np.float32))
    assert 0 <= resultado["prediccion"] <= 9
    assert abs(sum(resultado["probabilidades"]) - 1) < 1e-3


def test_contrato_de_entrada_del_modelo(modelo):
    # La aplicación asume este contrato; si un modelo nuevo lo cambia, no se despliega.
    assert modelo.forma_entrada[-3:] == [1, 28, 28]


# --------------------------------------------------------------------------
# 2. No hay un cambio significativo en la métrica (accuracy)
# --------------------------------------------------------------------------
def _accuracy(modelo, datos_prueba) -> float:
    imagenes, etiquetas = datos_prueba
    return float((modelo.predecir_lote(imagenes).argmax(axis=1) == etiquetas).mean())


def test_accuracy_no_es_menor_al_umbral(modelo, datos_prueba, config_modelo):
    acc = _accuracy(modelo, datos_prueba)
    minima = float(config_modelo["ACCURACY_MINIMA"])
    print(f"accuracy={acc:.4f} (mínimo {minima})")
    assert acc >= minima, f"Accuracy {acc:.4f} menor al mínimo permitido {minima}"


def test_accuracy_sin_cambio_significativo(modelo, datos_prueba, config_modelo):
    acc = _accuracy(modelo, datos_prueba)
    referencia = float(config_modelo["ACCURACY_REFERENCIA"])
    tolerancia = float(config_modelo["TOLERANCIA_ACCURACY"])
    print(f"accuracy={acc:.4f} referencia={referencia} cambio={acc - referencia:+.4f}")
    assert abs(acc - referencia) <= tolerancia, (
        f"La accuracy cambió {acc - referencia:+.4f} frente a la referencia {referencia} "
        f"(tolerancia ±{tolerancia})")


def test_recall_minimo_por_digito(modelo, datos_prueba):
    # Ningún dígito puede quedar muy mal clasificado aunque el promedio sea bueno.
    imagenes, etiquetas = datos_prueba
    pred = modelo.predecir_lote(imagenes).argmax(axis=1)
    recall = {d: float((pred[etiquetas == d] == d).mean()) for d in range(10)}
    assert min(recall.values()) >= 0.95, f"Recall por dígito: {recall}"


def test_latencia_de_inferencia(modelo, datos_prueba):
    imagenes, _ = datos_prueba
    inicio = time.perf_counter()
    modelo.predecir_lote(imagenes[:500])
    ms_por_imagen = (time.perf_counter() - inicio) / 500 * 1000
    assert ms_por_imagen < 20, f"Latencia {ms_por_imagen:.2f} ms por imagen"
