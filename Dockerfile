# ---------------------------------------------------------------------------
# Imagen del servicio de predicción (FastAPI + ONNX Runtime).
#
# El modelo .onnx NO está en el repositorio. La etapa build/promote del pipeline
# lo descarga primero del bucket (scripts/descargar_artefactos.sh --solo-modelo)
# a artefactos/modelo.onnx, y este Dockerfile lo copia dentro de la imagen.
#
# Construcción manual:
#   bash scripts/descargar_artefactos.sh --solo-modelo
#   docker build --build-arg MODELO_NOMBRE=mnist-8 --build-arg MODELO_VERSION=1.0.0 -t mnist-onnx .
# ---------------------------------------------------------------------------
FROM python:3.12-slim

ARG MODELO_NOMBRE=desconocido
ARG MODELO_VERSION=0.0.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    ENTORNO=local \
    MODELO_PATH=/servicio/modelo/modelo.onnx \
    MODELO_NOMBRE=${MODELO_NOMBRE} \
    MODELO_VERSION=${MODELO_VERSION}

WORKDIR /servicio

# 1) Dependencias primero, para aprovechar la caché de capas
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 2) Código de la aplicación y modelo descargado del bucket
COPY app/ ./app/
COPY artefactos/modelo.onnx ./modelo/modelo.onnx

# 3) Usuario sin privilegios
RUN useradd --create-home --uid 1000 servicio && chown -R servicio:servicio /servicio
USER servicio

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health').status == 200 else 1)"

# Cloud Run indica el puerto en la variable PORT; se escucha en 0.0.0.0
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
