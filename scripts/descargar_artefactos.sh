#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Descarga desde Azure Blob Storage los artefactos que NO están en el repo:
#   - el modelo ONNX           -> artefactos/modelo.onnx
#   - los datos de prueba      -> artefactos/datos_prueba.npz   (solo etapa test)
#
# Las ubicaciones se leen de config/modelo.env (MODELO_URI y DATOS_PRUEBA_URI).
#
# Uso:
#   bash scripts/descargar_artefactos.sh                # modelo + datos (etapa test)
#   bash scripts/descargar_artefactos.sh --solo-modelo  # solo modelo (etapa build)
#
# Requiere la CLI de Azure autenticada (en GitHub Actions lo hace azure/login con
# OIDC). El acceso es con la identidad (--auth-mode login): el contenedor es privado.
# ---------------------------------------------------------------------------
set -euo pipefail

cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source <(grep -E '^[A-Z_]+=' config/modelo.env)

mkdir -p artefactos

descargar() {   # $1 = URL del blob, $2 = archivo destino
  echo "Descargando $1"
  az storage blob download --blob-url "$1" --file "$2" --auth-mode login --overwrite --only-show-errors --output none
}

echo "Modelo: ${MODELO_NOMBRE} v${MODELO_VERSION}"
descargar "${MODELO_URI}" artefactos/modelo.onnx

if [[ "${1:-}" != "--solo-modelo" ]]; then
  descargar "${DATOS_PRUEBA_URI}" artefactos/datos_prueba.npz
fi

echo "Artefactos descargados:"
ls -l artefactos/
sha256sum artefactos/* 2>/dev/null || true
