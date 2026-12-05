"""
Pruebas de la API FastAPI (sin nube: el registro se escribe en una carpeta temporal).
"""

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from tests.conftest import RUTA_MODELO, _exigir


@pytest.fixture
def cliente(tmp_path, monkeypatch):
    _exigir(RUTA_MODELO)
    monkeypatch.setenv("ENTORNO", "test")
    monkeypatch.setenv("MODELO_PATH", str(RUTA_MODELO))
    monkeypatch.setenv("MODELO_NOMBRE", "mnist-prueba")
    monkeypatch.setenv("MODELO_VERSION", "9.9.9")
    monkeypatch.setenv("AZURE_STORAGE_CONNECTION_STRING", "")
    monkeypatch.setenv("CARPETA_PREDICCIONES_LOCAL", str(tmp_path))
    from app.main import app
    with TestClient(app) as c:
        c.carpeta = tmp_path
        yield c


def _png_base64(arreglo: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(arreglo.astype(np.uint8)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200
    assert r.json() == {"estado": "ok", "entorno": "test", "modelo": "mnist-prueba", "version_modelo": "9.9.9"}


def test_interfaz_web(cliente):
    r = cliente.get("/")
    assert r.status_code == 200
    assert "Clasificador de dígitos" in r.text and "TEST" in r.text


def test_predict_con_pixeles(cliente, datos_prueba):
    imagenes, etiquetas = datos_prueba
    r = cliente.post("/predict", json={"pixeles": imagenes[0].flatten().tolist()})
    assert r.status_code == 200
    cuerpo = r.json()
    assert cuerpo["prediccion"] == int(etiquetas[0])
    assert cuerpo["registrada"] is True and len(cuerpo["probabilidades"]) == 10


def test_predict_con_imagen_base64(cliente, datos_prueba):
    imagenes, etiquetas = datos_prueba
    # Se agranda la imagen para simular un dígito dibujado en la interfaz web
    grande = np.kron(imagenes[1], np.ones((10, 10)))
    r = cliente.post("/predict", json={"imagen_base64": _png_base64(grande), "origen": "web"})
    assert r.status_code == 200
    assert r.json()["prediccion"] == int(etiquetas[1])


def test_cada_prediccion_agrega_una_linea(cliente, datos_prueba):
    imagenes, _ = datos_prueba
    for i in range(3):
        cliente.post("/predict", json={"pixeles": imagenes[i].flatten().tolist()})
    lineas = (cliente.carpeta / "predicciones_test.txt").read_text(encoding="utf-8").splitlines()
    assert len(lineas) == 3
    assert all("entorno=test" in l and "prediccion=" in l and "modelo=mnist-prueba v9.9.9" in l for l in lineas)


@pytest.mark.parametrize("cuerpo", [
    {"pixeles": [0] * 10},                                  # tamaño incorrecto
    {"pixeles": [300] * 784},                               # fuera de rango
    {"imagen_base64": "esto-no-es-una-imagen"},             # base64 inválido
    {},                                                     # sin entrada
    {"pixeles": [0] * 784, "imagen_base64": "abc"},        # dos entradas a la vez
])
def test_predict_rechaza_entradas_invalidas(cliente, cuerpo):
    assert cliente.post("/predict", json=cuerpo).status_code == 422


def test_predict_rechaza_imagen_vacia(cliente):
    r = cliente.post("/predict", json={"imagen_base64": _png_base64(np.zeros((280, 280)))})
    assert r.status_code == 422
