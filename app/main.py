"""
API (FastAPI) e interfaz web para el modelo ONNX de MNIST.

Rutas:
    GET  /          Interfaz web: el usuario dibuja un dígito y obtiene la predicción
    POST /predict   API REST: recibe 784 píxeles o una imagen en base64, devuelve JSON
    GET  /health    Estado del servicio (lo usa la etapa de smoke test del pipeline)
    GET  /info      Entorno, modelo desplegado y destino del registro de predicciones
    GET  /docs      Documentación interactiva generada por FastAPI (OpenAPI)

Cada llamada a /predict agrega una línea a predicciones_<entorno>.txt en Azure Blob Storage.
"""

import hashlib
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field, model_validator

from app.config import cargar_configuracion
from app.modelo import ModeloONNX
from app.preprocesamiento import EntradaInvalida, desde_base64, desde_pixeles
from app.registro import RegistroPredicciones

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
CARPETA = Path(__file__).resolve().parent


class SolicitudPrediccion(BaseModel):
    """Se debe enviar exactamente una de las dos formas de entrada."""
    pixeles: list[float] | None = Field(None, description="784 valores entre 0 y 255 (imagen 28 x 28)")
    imagen_base64: str | None = Field(None, description="Imagen PNG/JPG codificada en base64")
    origen: str = Field("api", pattern="^(api|web)$", description="Quién hace la llamada")

    @model_validator(mode="after")
    def una_sola_entrada(self):
        if (self.pixeles is None) == (self.imagen_base64 is None):
            raise ValueError("Envíe 'pixeles' o 'imagen_base64' (exactamente uno de los dos)")
        return self


@asynccontextmanager
async def ciclo_de_vida(app: FastAPI):
    # El modelo se carga una sola vez, al arrancar el contenedor.
    cfg = cargar_configuracion()
    app.state.cfg = cfg
    app.state.modelo = ModeloONNX(cfg.modelo_path)
    app.state.registro = RegistroPredicciones(cfg.entorno, cfg.conexion_storage,
                                              cfg.contenedor_storage, cfg.carpeta_local)
    log.info("Modelo %s v%s cargado | entorno=%s | registro=%s",
             cfg.modelo_nombre, cfg.modelo_version, cfg.entorno, app.state.registro.destino)
    yield


app = FastAPI(title="Clasificador de dígitos MNIST (ONNX)", version="1.0.0", lifespan=ciclo_de_vida)
app.mount("/static", StaticFiles(directory=CARPETA / "static"), name="static")
plantillas = Jinja2Templates(directory=CARPETA / "templates")


@app.get("/", response_class=HTMLResponse)
def inicio(request: Request):
    cfg = request.app.state.cfg
    return plantillas.TemplateResponse(request, "index.html", {"cfg": cfg})


@app.post("/predict")
def predecir(solicitud: SolicitudPrediccion, request: Request):
    cfg = request.app.state.cfg
    inicio = time.perf_counter()
    try:
        imagen = (desde_pixeles(solicitud.pixeles) if solicitud.pixeles is not None
                  else desde_base64(solicitud.imagen_base64))
    except EntradaInvalida as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    resultado = request.app.state.modelo.predecir(imagen)
    latencia_ms = round((time.perf_counter() - inicio) * 1000, 2)
    fecha = datetime.now(timezone.utc).isoformat(timespec="seconds")

    # Una línea por predicción en predicciones_<entorno>.txt
    huella = hashlib.sha1(imagen.astype("uint8").tobytes()).hexdigest()[:12]
    linea = (f"{fecha} | entorno={cfg.entorno} | modelo={cfg.modelo_nombre} v{cfg.modelo_version} | "
             f"origen={solicitud.origen} | prediccion={resultado['prediccion']} | "
             f"confianza={resultado['confianza']:.4f} | latencia_ms={latencia_ms} | imagen_sha1={huella}")
    try:
        request.app.state.registro.registrar(linea)
        registrada = True
    except Exception:  # el registro nunca debe impedir responder al usuario
        log.exception("No se pudo registrar la predicción")
        registrada = False

    return {
        **resultado,
        "entorno": cfg.entorno,
        "modelo": cfg.modelo_nombre,
        "version_modelo": cfg.modelo_version,
        "latencia_ms": latencia_ms,
        "fecha": fecha,
        "registrada": registrada,
    }


@app.get("/health")
def health(request: Request):
    cfg = request.app.state.cfg
    return {"estado": "ok", "entorno": cfg.entorno, "modelo": cfg.modelo_nombre,
            "version_modelo": cfg.modelo_version}


@app.get("/info")
def info(request: Request):
    cfg = request.app.state.cfg
    return {"entorno": cfg.entorno, "modelo": cfg.modelo_nombre, "version_modelo": cfg.modelo_version,
            "entrada_modelo": request.app.state.modelo.forma_entrada,
            "registro_predicciones": request.app.state.registro.destino}
