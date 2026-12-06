#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# Configuración inicial de Azure (se ejecuta UNA sola vez, en Azure Cloud Shell).
#
# Crea en el grupo de recursos rg-mlops-onnx:
#   1. Cuenta de Storage + contenedor "mlops" (el bucket del proyecto) con:
#        modelos/mnist-8.onnx, modelos/mnist-12.onnx   (ONNX Model Zoo)
#        datos/mnist_test.npz                           (10.000 imágenes de prueba)
#        predicciones/                                  (los .txt de cada entorno)
#   2. Azure Container Registry (imágenes Docker)
#   3. Entorno de Container Apps + dos apps: mnist-onnx-dev y mnist-onnx-prod
#   4. Identidad administrada para GitHub Actions con credenciales federadas
#      (OIDC): GitHub entra a Azure SIN contraseñas y solo desde este repositorio.
#
# Uso en Cloud Shell (Bash):
#   curl -sL https://raw.githubusercontent.com/<usuario>/<repo>/dev/infra/setup_azure.sh \
#     | bash -s -- <usuario>/<repo>
#
# Variables opcionales: REGION (por defecto eastus) y SUFIJO (por defecto angrino).
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_GITHUB="${1:?Indique el repositorio de GitHub como usuario/repositorio}"
REGION="${REGION:-eastus}"
SUFIJO="${SUFIJO:-angrino}"
GRUPO="rg-mlops-onnx"
CUENTA="mlopsonnx${SUFIJO}"           # cuenta de Storage (nombre global, 3-24 minúsculas)
CONTENEDOR="mlops"
ACR="acrmlopsonnx${SUFIJO}"           # Container Registry (nombre global)
ENTORNO_APPS="cae-mlops-onnx"
IDENTIDAD="id-github-despliegue"
RAW="https://raw.githubusercontent.com/${REPO_GITHUB}/dev"
ZOO="https://github.com/onnx/models/raw/main/validated/vision/classification/mnist/model"

SUSCRIPCION=$(az account show --query id -o tsv)
TENANT=$(az account show --query tenantId -o tsv)

# Las suscripciones de estudiante restringen las regiones con una política de Azure.
# Si la región elegida no está permitida, se usa una permitida (de preferencia en América).
PERMITIDAS=$(az policy assignment list --disable-scope-strict-match \
  --query "[].parameters.listOfAllowedLocations.value[]" -o tsv 2>/dev/null | tr -d '\r' | sort -u || true)
if [ -n "$PERMITIDAS" ]; then
  echo "Regiones permitidas por la suscripción: $(echo $PERMITIDAS)"
  if ! echo "$PERMITIDAS" | grep -qx "$REGION"; then
    for R in eastus2 centralus southcentralus westus2 westus3 northcentralus westus canadacentral brazilsouth \
             mexicocentral northeurope westeurope uksouth francecentral swedencentral; do
      if echo "$PERMITIDAS" | grep -qx "$R"; then REGION="$R"; break; fi
    done
    echo "$PERMITIDAS" | grep -qx "$REGION" || REGION=$(echo "$PERMITIDAS" | head -n 1)
  fi
fi
echo "Suscripción: $(az account show --query name -o tsv) (${SUSCRIPCION}) | región elegida: ${REGION}"

echo "== 0. Registrar proveedores de recursos"
for P in Microsoft.App Microsoft.ContainerRegistry Microsoft.Storage Microsoft.ManagedIdentity Microsoft.OperationalInsights; do
  az provider register --namespace "$P" --wait --output none
done
az extension add --name containerapp --upgrade --only-show-errors --output none

echo "== 1. Grupo de recursos y Storage"
# (el grupo solo guarda metadatos; si ya existe en otra región, se reutiliza)
az group show --name "$GRUPO" --output none 2>/dev/null || \
  az group create --name "$GRUPO" --location "$REGION" --output none
az storage account create --name "$CUENTA" --resource-group "$GRUPO" --location "$REGION" \
  --sku Standard_LRS --kind StorageV2 --allow-blob-public-access false --min-tls-version TLS1_2 --output none
CONEXION=$(az storage account show-connection-string --name "$CUENTA" --resource-group "$GRUPO" -o tsv)
az storage container create --name "$CONTENEDOR" --connection-string "$CONEXION" --output none

echo "== 2. Subir modelos ONNX y datos de prueba al contenedor '${CONTENEDOR}'"
TMP=$(mktemp -d)
for V in 8 12; do
  curl -sfL -o "${TMP}/mnist-${V}.onnx" "${ZOO}/mnist-${V}.onnx"
  az storage blob upload --connection-string "$CONEXION" --container-name "$CONTENEDOR" \
    --name "modelos/mnist-${V}.onnx" --file "${TMP}/mnist-${V}.onnx" --overwrite --only-show-errors --output none
done
python3 -c "import numpy" 2>/dev/null || python3 -m pip install --user --quiet numpy
curl -sfL -o "${TMP}/preparar_datos_prueba.py" "${RAW}/scripts/preparar_datos_prueba.py"
python3 "${TMP}/preparar_datos_prueba.py" "${TMP}/mnist_test.npz"
az storage blob upload --connection-string "$CONEXION" --container-name "$CONTENEDOR" \
  --name "datos/mnist_test.npz" --file "${TMP}/mnist_test.npz" --overwrite --only-show-errors --output none
# Archivos de predicciones vacíos, como Append Blobs (la app solo les agrega líneas)
: > "${TMP}/vacio.txt"
for E in dev prod; do
  EXISTE=$(az storage blob exists --connection-string "$CONEXION" --container-name "$CONTENEDOR" \
    --name "predicciones/predicciones_${E}.txt" --query exists -o tsv)
  if [ "$EXISTE" != "true" ]; then       # nunca borra predicciones ya registradas
    az storage blob upload --connection-string "$CONEXION" --container-name "$CONTENEDOR" \
      --name "predicciones/predicciones_${E}.txt" --file "${TMP}/vacio.txt" --type append \
      --content-type "text/plain; charset=utf-8" --overwrite true --only-show-errors --output none
  fi
done
az storage blob list --connection-string "$CONEXION" --container-name "$CONTENEDOR" \
  --query "[].{blob:name, bytes:properties.contentLength}" -o table

echo "== 3. Container Registry (imagen inicial de marcador de posición)"
az acr show --name "$ACR" --output none 2>/dev/null || \
  az acr create --name "$ACR" --resource-group "$GRUPO" --location "$REGION" --sku Basic --output none
az acr import --name "$ACR" --source mcr.microsoft.com/k8se/quickstart:latest --image mnist-onnx:inicial --force --output none
# Las apps descargan las imágenes con el usuario del registro; la contraseña queda
# como secreto cifrado dentro de cada Container App (no en el código ni en GitHub).
az acr update --name "$ACR" --admin-enabled true --output none
ACR_USUARIO=$(az acr credential show --name "$ACR" --query username -o tsv)
ACR_CLAVE=$(az acr credential show --name "$ACR" --query "passwords[0].value" -o tsv)

echo "== 4. Entorno de Container Apps y aplicaciones dev y prod"
az containerapp env show --name "$ENTORNO_APPS" --resource-group "$GRUPO" --output none 2>/dev/null || \
  az containerapp env create --name "$ENTORNO_APPS" --resource-group "$GRUPO" --location "$REGION" \
    --logs-destination none --output none
echo "Esperando a que las credenciales del registro queden activas..."
for i in $(seq 1 12); do
  az acr repository show-tags --name "$ACR" --repository mnist-onnx --username "$ACR_USUARIO" \
    --password "$ACR_CLAVE" --output none 2>/dev/null && break
  sleep 10
done
sleep 20

crear_o_reparar() {  # $1 = dev | prod
  local APP="mnist-onnx-$1"
  local ESTADO
  ESTADO=$(az containerapp show --name "$APP" --resource-group "$GRUPO" \
    --query "{p:properties.provisioningState, i:identity.type}" -o tsv 2>/dev/null || true)
  if [ -n "$ESTADO" ] && [ "$(echo "$ESTADO" | cut -f1)" = "Succeeded" ] && ! echo "$ESTADO" | grep -q "SystemAssigned"; then
    echo "   ${APP} ya existe y está sana: se conserva"
    return 0
  fi
  if [ -n "$ESTADO" ]; then
    # Quedó a medias en un intento anterior: se borra (no tiene datos) y se crea limpia.
    echo "   ${APP} quedó defectuosa (${ESTADO//$'\t'/ / }): se elimina y se vuelve a crear"
    az containerapp delete --name "$APP" --resource-group "$GRUPO" --yes --output none
  fi
  if true; then
    az containerapp create --name "$APP" --resource-group "$GRUPO" --environment "$ENTORNO_APPS" \
      --image "${ACR}.azurecr.io/mnist-onnx:inicial" \
      --registry-server "${ACR}.azurecr.io" --registry-username "$ACR_USUARIO" --registry-password "$ACR_CLAVE" \
      --ingress external --target-port 80 \
      --cpu 0.5 --memory 1.0Gi --min-replicas 0 --max-replicas 2 \
      --secrets "conexion-storage=${CONEXION}" \
      --env-vars "ENTORNO=$1" "CONTENEDOR_STORAGE=${CONTENEDOR}" "AZURE_STORAGE_CONNECTION_STRING=secretref:conexion-storage" \
      --output none
  fi
}
for E in dev prod; do
  for INTENTO in 1 2 3; do
    echo "-- Container App mnist-onnx-${E} (intento ${INTENTO})"
    crear_o_reparar "$E" && break
    [ "$INTENTO" = 3 ] && { echo "No se pudo crear mnist-onnx-${E}"; exit 1; }
    sleep 30
  done
done

echo "== 5. Identidad de GitHub Actions (OIDC, sin contraseñas)"
az identity create --name "$IDENTIDAD" --resource-group "$GRUPO" --location "$REGION" --output none
CLIENT_ID=$(az identity show --name "$IDENTIDAD" --resource-group "$GRUPO" --query clientId -o tsv)
PRINCIPAL_ID=$(az identity show --name "$IDENTIDAD" --resource-group "$GRUPO" --query principalId -o tsv)
asignar() {  # $1 = rol, $2 = alcance
  az role assignment create --assignee-object-id "$PRINCIPAL_ID" --assignee-principal-type ServicePrincipal \
    --role "$1" --scope "$2" --only-show-errors --output none
}
asignar "Contributor" "$(az group show --name "$GRUPO" --query id -o tsv)"
asignar "AcrPush" "$(az acr show --name "$ACR" --query id -o tsv)"
asignar "Storage Blob Data Reader" "$(az storage account show --name "$CUENTA" --resource-group "$GRUPO" --query id -o tsv)"
# GitHub puede emitir el "subject" del token en dos formatos:
#   clásico:              repo:usuario/repositorio:ref:refs/heads/dev
#   con IDs inmutables:   repo:usuario@<id>/repositorio@<id>:ref:refs/heads/dev
# Se registran ambos para que el login funcione con cualquiera de los dos.
INFO_REPO=$(curl -sf "https://api.github.com/repos/${REPO_GITHUB}")
ID_USUARIO=$(echo "$INFO_REPO" | python3 -c "import sys,json;print(json.load(sys.stdin)['owner']['id'])")
ID_REPO=$(echo "$INFO_REPO" | python3 -c "import sys,json;print(json.load(sys.stdin)['id'])")
REPO_CON_IDS="${REPO_GITHUB%%/*}@${ID_USUARIO}/${REPO_GITHUB##*/}@${ID_REPO}"
for PREFIJO in "github:${REPO_GITHUB}" "gh-id:${REPO_CON_IDS}"; do
  for S in "ref:refs/heads/dev" "ref:refs/heads/prod" "environment:dev" "environment:prod"; do
    NOMBRE_CRED="${PREFIJO%%:*}-$(echo "$S" | tr ':/' '--')"
    az identity federated-credential show --name "$NOMBRE_CRED" --identity-name "$IDENTIDAD" \
      --resource-group "$GRUPO" --output none 2>/dev/null && continue
    az identity federated-credential create --name "$NOMBRE_CRED" \
      --identity-name "$IDENTIDAD" --resource-group "$GRUPO" \
      --issuer "https://token.actions.githubusercontent.com" --subject "repo:${PREFIJO#*:}:${S}" \
      --audiences "api://AzureADTokenExchange" --output none
  done
done

echo
echo "================ LISTO: copie estos valores ================"
echo "AZURE_CLIENT_ID=${CLIENT_ID}"
echo "AZURE_TENANT_ID=${TENANT}"
echo "AZURE_SUBSCRIPTION_ID=${SUSCRIPCION}"
echo "GRUPO=${GRUPO}"
echo "ACR=${ACR}"
echo "CUENTA_STORAGE=${CUENTA}"
for E in dev prod; do
  echo "URL_${E^^}=https://$(az containerapp show --name "mnist-onnx-${E}" --resource-group "$GRUPO" \
    --query properties.configuration.ingress.fqdn -o tsv)"
done
echo "============================================================"
