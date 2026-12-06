# Sistema de despliegue automático de modelos ONNX

**Proyecto final, *Machine Learning Operations – MLOps 262*, Maestría en Ingeniería de la Investigación, Universidad Icesi.**
Autor: Diego Angrino.

Sistema de CI/CD que despliega **automáticamente** un modelo de Machine Learning en formato **ONNX**. Cada vez que se hace *push* a la rama `dev` o a la rama `prod`, GitHub Actions:

1. descarga el modelo y los datos de prueba desde **Azure Blob Storage** (el bucket del proyecto) y prueba el modelo;
2. construye un contenedor Docker con una aplicación **FastAPI** y lo publica en **Azure Container Registry**;
3. actualiza el **endpoint de Azure Container Apps** de esa rama.

Cada predicción que hacen los usuarios queda registrada en `predicciones_dev.txt` o `predicciones_prod.txt`, dentro del mismo almacenamiento.

| Entorno | Rama | Endpoint (interfaz web + API) |
|---|---|---|
| **Desarrollo** | `dev` | https://mnist-onnx-dev.thankfulbush-6c2b10ed.westus2.azurecontainerapps.io |
| **Producción** | `prod` | https://mnist-onnx-prod.thankfulbush-6c2b10ed.westus2.azurecontainerapps.io |

---

## Tabla de contenido

1. [Arquitectura](#1-arquitectura)
2. [Modelo ONNX](#2-modelo-onnx)
3. [Ramas y despliegue de un modelo nuevo](#3-ramas-y-despliegue-de-un-modelo-nuevo)
4. [Pipeline de CI/CD (GitHub Actions)](#4-pipeline-de-cicd-github-actions)
5. [Datos de prueba y pruebas unitarias](#5-datos-de-prueba-y-pruebas-unitarias)
6. [Aplicación: interfaz web y API](#6-aplicación-interfaz-web-y-api)
7. [Registro de predicciones](#7-registro-de-predicciones)
8. [Estructura del repositorio](#8-estructura-del-repositorio)
9. [Infraestructura en Azure](#9-infraestructura-en-azure)
10. [Ejecución local](#10-ejecución-local)
11. [Decisiones de diseño](#11-decisiones-de-diseño)

---

## 1. Arquitectura

```mermaid
flowchart LR
    DEV["Desarrollador"] -->|"push a dev o prod"| GH["Repositorio GitHub<br/>ramas dev y prod<br/>sin .onnx ni datos"]
    GH --> GA

    subgraph GA["GitHub Actions"]
        direction TB
        T["1. test<br/>descarga modelo + datos<br/>pytest"] --> B["2. build/promote<br/>descarga modelo, docker build,<br/>push y deploy"]
        B --> S["3. smoke-test<br/>health + predict +<br/>verifica el .txt"]
    end

    subgraph AZ["Azure - grupo rg-mlops-onnx"]
        direction TB
        BLOB[("Blob Storage<br/>contenedor mlops<br/>modelos/ datos/ predicciones/")]
        ACR["Container Registry<br/>imágenes Docker"]
        CD["Container App<br/>mnist-onnx-dev"]
        CP["Container App<br/>mnist-onnx-prod"]
    end

    T -->|"lee modelo y datos"| BLOB
    B -->|"lee modelo"| BLOB
    B -->|"publica imagen"| ACR
    B -->|"rama dev"| CD
    B -->|"rama prod"| CP
    U["Usuario final"] --> CD
    U --> CP
    CD -->|"predicciones_dev.txt"| BLOB
    CP -->|"predicciones_prod.txt"| BLOB
```

| Componente | Tecnología | Función |
|---|---|---|
| Código y versiones | GitHub (ramas `dev` y `prod`) | Fuente de verdad del código, de la configuración y de la referencia al modelo |
| CI/CD | GitHub Actions | Etapas test → build/promote → smoke-test en cada push |
| Almacenamiento ("bucket") | Azure Blob Storage, contenedor privado `mlops` | Modelos ONNX, datos de prueba y archivos de predicciones |
| Registro de imágenes | Azure Container Registry | Imágenes Docker etiquetadas con el commit y la rama |
| Despliegue | Azure Container Apps | Una aplicación por rama, cada una con su URL https (endpoint) |
| Aplicación | FastAPI + ONNX Runtime | Interfaz web para dibujar un dígito y API REST `/predict` |
| Autenticación | OIDC + identidad administrada con credenciales federadas | GitHub Actions entra a Azure **sin contraseñas** guardadas |

---

## 2. Modelo ONNX

| Aspecto | Detalle |
|---|---|
| Modelo | **MNIST** del [ONNX Model Zoo](https://github.com/onnx/models/tree/main/validated/vision/classification/mnist): red convolucional que reconoce dígitos manuscritos del 0 al 9 |
| Versiones disponibles en el almacenamiento | `mnist-8.onnx` (opset 8, versión 1.0.0, **modelo inicial en producción**) y `mnist-12.onnx` (opset 12, versión 2.0.0, **modelo nuevo** para demostrar el despliegue automático) |
| Entrada | `Input3`: float32 `[1, 1, 28, 28]`, píxeles de 0 a 255, dígito blanco sobre fondo negro |
| Salida | `Plus214_Output_0`: float32 `[1, 10]`, un puntaje por dígito (se convierte a probabilidades con softmax) |
| Desempeño medido | Accuracy de **0,9891** en las 10.000 imágenes de prueba de MNIST |
| Ubicación | `https://mlopsonnxangrino.blob.core.windows.net/mlops/modelos/`. **El archivo `.onnx` no está en el repositorio** (está en `.gitignore`) |

**¿Cómo se referencia el modelo?** En [`config/modelo.env`](config/modelo.env):

```env
MODELO_NOMBRE=mnist-8
MODELO_VERSION=1.0.0
MODELO_URI=https://mlopsonnxangrino.blob.core.windows.net/mlops/modelos/mnist-8.onnx
DATOS_PRUEBA_URI=https://mlopsonnxangrino.blob.core.windows.net/mlops/datos/mnist_test.npz
ACCURACY_MINIMA=0.98
ACCURACY_REFERENCIA=0.9891
TOLERANCIA_ACCURACY=0.01
```

El script [`scripts/descargar_artefactos.sh`](scripts/descargar_artefactos.sh) lee este archivo y descarga el modelo con `az storage blob download` en las etapas test y build/promote. El contenedor es **privado**: solo la identidad del pipeline puede leerlo.

---

## 3. Ramas y despliegue de un modelo nuevo

| Rama | Propósito | Container App | Etiqueta del entorno en la interfaz |
|---|---|---|---|
| `dev` | Probar modelos y cambios nuevos | `mnist-onnx-dev` | Cabecera **naranja**, "DEV" |
| `prod` | Lo que usan los usuarios finales | `mnist-onnx-prod` | Cabecera **verde**, "PROD" |

**Flujo para desplegar un modelo nuevo** (por ejemplo, pasar de `mnist-8` a `mnist-12`):

1. El modelo nuevo está en el almacenamiento: `modelos/mnist-12.onnx`.
2. En la rama `dev` se edita `config/modelo.env`: `MODELO_NOMBRE=mnist-12`, `MODELO_VERSION=2.0.0` y `MODELO_URI=.../modelos/mnist-12.onnx`.
3. `git commit` + `git push origin dev` → el pipeline prueba el modelo nuevo y, si pasa, **actualiza el endpoint dev**.
4. Se verifica el endpoint dev. Si todo está bien, se integra en producción: `git checkout prod && git merge dev && git push origin prod`.
5. El pipeline corre de nuevo sobre `prod` y **actualiza el endpoint prod**.

Si el modelo nuevo no cumple las pruebas (por ejemplo, su accuracy baja más de 1 punto), la etapa **test falla y el endpoint no cambia**: los usuarios siguen usando el modelo anterior.

---

## 4. Pipeline de CI/CD (GitHub Actions)

Archivo: [`.github/workflows/ci-cd.yml`](.github/workflows/ci-cd.yml). Se dispara con **cada push a `dev` o `prod`** (y manualmente con *workflow_dispatch*).

| Etapa | Pasos | Si falla |
|---|---|---|
| **1. test** | Instala dependencias → se autentica en Azure (OIDC) → **descarga el modelo y los datos de prueba del almacenamiento** → corre `pytest` (18 pruebas) → publica las métricas en el resumen del job y guarda el reporte JUnit | No se construye ni se despliega nada |
| **2. build/promote** | Se autentica → **descarga el modelo del almacenamiento** → `docker build` (copia el modelo en la imagen) → `docker push` a Azure Container Registry (etiquetas `<commit>` y `<rama>`) → `az containerapp update` sobre `mnist-onnx-<rama>` (crea una revisión nueva) → publica la URL del endpoint | El endpoint conserva la revisión anterior |
| **3. smoke-test** (extra) | Llama a `/health` del endpoint recién desplegado y verifica que sirva la versión de `config/modelo.env` → hace un `POST /predict` → comprueba que el archivo `predicciones_<rama>.txt` tenga una línea nueva | Alerta de que el despliegue no quedó bien |

Detalles importantes:
- **Un endpoint por rama:** la aplicación se llama `mnist-onnx-${{ github.ref_name }}`, así que la misma definición sirve para `dev` y `prod`.
- **Entornos de GitHub:** el job build/promote usa `environment: dev|prod`, de modo que la pestaña *Environments* del repositorio muestra el historial de despliegues con su URL.
- **Revisiones trazables:** cada despliegue crea una revisión nueva de Container Apps que usa la imagen etiquetada con el commit (`mnist-onnx:<commit>`), así que siempre se sabe qué código y qué modelo está sirviendo cada endpoint.
- **Sin despliegues simultáneos:** `concurrency` evita que dos pushes seguidos a la misma rama se desplieguen al mismo tiempo.
- **Sin contraseñas:** GitHub obtiene un token OIDC que Azure solo acepta si viene de **este repositorio** y de la rama o entorno `dev` o `prod`.

---

## 5. Datos de prueba y pruebas unitarias

### Datos de prueba

| Aspecto | Detalle |
|---|---|
| Origen | Conjunto de prueba oficial de MNIST (10.000 imágenes que el modelo no vio al entrenar) |
| Formato | `mnist_test.npz`: `imagenes` uint8 `(10000, 28, 28)` y `etiquetas` uint8 `(10000,)` |
| Ubicación | `https://mlopsonnxangrino.blob.core.windows.net/mlops/datos/mnist_test.npz`. **No está en el repositorio** |
| Cómo se generó | [`scripts/preparar_datos_prueba.py`](scripts/preparar_datos_prueba.py), ejecutado por `infra/setup_azure.sh` |
| Cómo se obtiene en CI | `bash scripts/descargar_artefactos.sh` en la etapa test |

### Pruebas ([`tests/`](tests/))

| Prueba | Qué verifica | Requisito del enunciado |
|---|---|---|
| `test_modelo_responde_con_entrada_definida` | Con 5 imágenes definidas (dígitos 7, 2, 1, 0, 4), el modelo responde 10 puntajes finitos por imagen y acierta las 5 | **Prueba 1: el modelo responde con datos definidos** |
| `test_accuracy_no_es_menor_al_umbral` | Accuracy sobre las 10.000 imágenes ≥ `ACCURACY_MINIMA` (0,98) | **Prueba 2: la métrica no es menor a un límite** |
| `test_accuracy_sin_cambio_significativo` | \|accuracy − `ACCURACY_REFERENCIA`\| ≤ `TOLERANCIA_ACCURACY` (±0,01 frente a 0,9891) | **Prueba 2: no hay un cambio significativo** |
| `test_modelo_responde_con_imagen_en_blanco` | Una imagen vacía no hace fallar al modelo y las probabilidades suman 1 | Robustez |
| `test_contrato_de_entrada_del_modelo` | La entrada sigue siendo `[1, 28, 28]`; un modelo con otro contrato no se despliega | Compatibilidad con la aplicación |
| `test_recall_minimo_por_digito` | Ningún dígito tiene recall < 0,95 | Que el promedio no oculte un dígito mal clasificado |
| `test_latencia_de_inferencia` | < 20 ms por imagen | Desempeño |
| `tests/test_app.py` (11 pruebas) | `/health`, interfaz web, `/predict` con píxeles y con imagen, **una línea por predicción** en el `.txt`, rechazo de entradas inválidas (422) | La aplicación funciona antes de desplegarla |

---

## 6. Aplicación: interfaz web y API

**Interfaz web** (`GET /`): el usuario **dibuja un dígito** con el mouse o el dedo, o carga una imagen, y obtiene el dígito predicho, la confianza y la probabilidad de cada clase. La cabecera muestra el **entorno** (DEV o PROD) y el **modelo y la versión** desplegados.

**API REST:**

| Ruta | Método | Descripción |
|---|---|---|
| `/predict` | POST | Recibe `{"pixeles": [784 valores 0-255]}` o `{"imagen_base64": "<PNG/JPG>"}` y devuelve la predicción en JSON |
| `/health` | GET | Estado, entorno y versión del modelo |
| `/info` | GET | Además, la forma de entrada del modelo y el destino del registro de predicciones |
| `/docs` | GET | Documentación interactiva (OpenAPI), generada por FastAPI |

Ejemplo con `curl` (Git Bash o Linux):

```bash
URL=https://mnist-onnx-dev.thankfulbush-6c2b10ed.westus2.azurecontainerapps.io
curl -s "$URL/health"
curl -s -X POST "$URL/predict" -H "Content-Type: application/json" \
  -d "{\"pixeles\": [$(python -c "print(','.join(['0']*784))")]}"
```

Respuesta de ejemplo:

```json
{
  "prediccion": 7, "confianza": 1.0,
  "probabilidades": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
  "entorno": "dev", "modelo": "mnist-8", "version_modelo": "1.0.0",
  "latencia_ms": 0.68, "fecha": "2026-12-05T01:41:52+00:00", "registrada": true
}
```

Para que un dígito dibujado a mano se parezca a los de MNIST, [`app/preprocesamiento.py`](app/preprocesamiento.py) aplica el mismo proceso con el que se creó ese dataset: recorta el trazo, lo escala a 20 × 20 y lo centra por su centro de masa en una imagen de 28 × 28.

---

## 7. Registro de predicciones

Cada llamada a `/predict` (desde la web o desde la API) **agrega una línea** al archivo de su entorno:

| Entorno | Archivo |
|---|---|
| dev | `https://mlopsonnxangrino.blob.core.windows.net/mlops/predicciones/predicciones_dev.txt` |
| prod | `https://mlopsonnxangrino.blob.core.windows.net/mlops/predicciones/predicciones_prod.txt` |

Formato de cada línea:

```
2026-12-05T01:41:52+00:00 | entorno=dev | modelo=mnist-8 v1.0.0 | origen=api | prediccion=7 | confianza=1.0000 | latencia_ms=0.68 | imagen_sha1=673cc85b280d
```

Así se puede monitorear después: cuántas predicciones hace cada modelo, la distribución de dígitos, la confianza media y la latencia. Se guarda una huella (`imagen_sha1`) de la imagen, no la imagen.

**Cómo se garantiza que no se pierdan líneas:** los archivos son **Append Blobs**, un tipo de blob de Azure diseñado para agregar bloques al final de forma atómica ([`app/registro.py`](app/registro.py)). Aunque varias réplicas escriban al mismo tiempo, cada línea entra completa. Se verificó con el emulador oficial Azurite: 40 escrituras simultáneas desde 2 instancias produjeron exactamente 40 líneas nuevas, sin pérdidas.

Para ver el archivo, desde el portal de Azure (*Storage account → Contenedores → mlops → predicciones*) o con:

```bash
az storage blob download --blob-url https://mlopsonnxangrino.blob.core.windows.net/mlops/predicciones/predicciones_prod.txt \
  --file - --auth-mode login
```

---

## 8. Estructura del repositorio

```
mlops-despliegue-automatico-onnx/
├── .github/workflows/ci-cd.yml   # Pipeline: test -> build/promote -> smoke-test
├── app/
│   ├── main.py                   # FastAPI: /, /predict, /health, /info
│   ├── modelo.py                 # Carga e inferencia del modelo ONNX
│   ├── preprocesamiento.py       # Dibujo o imagen -> 28 x 28 estilo MNIST
│   ├── registro.py               # Registro de predicciones (Append Blob)
│   ├── config.py                 # Configuración por variables de entorno
│   ├── templates/index.html      # Interfaz web (lienzo para dibujar)
│   └── static/style.css
├── config/modelo.env             # Referencia al modelo y umbrales de las pruebas
├── infra/setup_azure.sh          # Crea toda la infraestructura en Azure (una vez)
├── scripts/
│   ├── descargar_artefactos.sh   # Descarga modelo y datos del almacenamiento (CI/CD)
│   ├── preparar_datos_prueba.py  # Genera mnist_test.npz
│   └── evaluar_modelo.py         # Reporte de métricas para el resumen del job
├── tests/
│   ├── conftest.py
│   ├── test_modelo.py            # Pruebas del modelo (respuesta y métrica)
│   └── test_app.py               # Pruebas de la API
├── Dockerfile
├── requirements.txt              # Dependencias de la aplicación
├── requirements-dev.txt          # + pytest y httpx para la etapa test
└── .gitignore                    # Excluye *.onnx, *.npz y artefactos/
```

---

## 9. Infraestructura en Azure

Toda la infraestructura se crea con un solo script, [`infra/setup_azure.sh`](infra/setup_azure.sh), ejecutado una vez en **Azure Cloud Shell**:

```bash
curl -sL https://raw.githubusercontent.com/angrinochirandiegofernando-bot/mlops-despliegue-automatico-onnx/dev/infra/setup_azure.sh \
  | bash -s -- angrinochirandiegofernando-bot/mlops-despliegue-automatico-onnx
```

| Recurso | Nombre | Configuración |
|---|---|---|
| Grupo de recursos | `rg-mlops-onnx` | Agrupa todo el proyecto |
| Storage + contenedor | `mlopsonnxangrino` / `mlops` | Privado (sin acceso público), TLS 1.2 |
| Container Registry | `acrmlopsonnxangrino` | SKU Basic |
| Entorno de Container Apps | `cae-mlops-onnx` | Sin envío de logs a Log Analytics, para no generar costo |
| Container Apps | `mnist-onnx-dev`, `mnist-onnx-prod` | 0,5 vCPU, 1 GiB, de **0 a 2 réplicas**, ingreso https público |
| Identidad de GitHub | `id-github-despliegue` | Roles: Contributor (grupo), AcrPush (registro), Storage Blob Data Reader (almacenamiento). Credenciales federadas solo para este repositorio |

**Secretos:** la cadena de conexión que usan las apps para escribir los `.txt` se guarda como **secreto de Container Apps** (cifrado). No está en el código, ni en la imagen, ni en GitHub.

**Costo:** se usa la suscripción **Azure for Students** (100 USD de crédito, sin tarjeta). Las Container Apps escalan a **cero réplicas** sin tráfico y entran en la concesión gratuita mensual. Container Registry Basic cuesta unos 0,17 USD por día del crédito, y el almacenamiento usa unos pocos MB.

---

## 10. Ejecución local

```bash
# 1. Dependencias
pip install -r requirements-dev.txt

# 2. Modelo y datos de prueba desde el almacenamiento (requiere `az login`)
bash scripts/descargar_artefactos.sh

# 3. Pruebas
python -m pytest -v

# 4. Aplicación en http://localhost:8080 (sin Azure: las predicciones van a predicciones_locales/)
uvicorn app.main:app --port 8080

# 5. O con Docker
docker build --build-arg MODELO_NOMBRE=mnist-8 --build-arg MODELO_VERSION=1.0.0 -t mnist-onnx .
docker run -p 8080:8080 -e ENTORNO=local mnist-onnx
```

---

## 11. Decisiones de diseño

| Decisión | Alternativas | Justificación |
|---|---|---|
| **Azure Container Apps** para los endpoints | AWS ECS + EC2, Google Cloud Run | Cada rama tiene su URL https sin administrar servidores, escala a cero y se actualiza con un solo comando. Azure for Students no requiere tarjeta |
| **Azure Blob Storage** como bucket | Google Drive, base de datos | Es almacenamiento de objetos real, con control de acceso por identidad y CLI para CI/CD. Los Append Blobs resuelven el registro concurrente de predicciones |
| **FastAPI** | Streamlit, Flask | Da en una sola aplicación la interfaz web y una API REST con validación (Pydantic) y documentación automática |
| **Modelo dentro de la imagen** (copiado al construir) | Descargarlo al arrancar el contenedor | Cada imagen queda inmutable: la imagen de un commit siempre tiene el mismo modelo, lo que permite volver a una revisión anterior con seguridad |
| **Referencia al modelo en `config/modelo.env`** | Variable de GitHub | El cambio de modelo queda en el historial de Git y viaja con el merge de `dev` a `prod` |
| **OIDC con credenciales federadas** | Contraseña de service principal en un secreto | Sin credenciales de larga duración que se puedan filtrar |
| **Prueba de métrica de dos lados** (mínimo + tolerancia) | Solo un mínimo | Detecta tanto una caída como un cambio inesperado frente al modelo en producción |
| **Etapa extra smoke-test** | Solo test + build/promote | Confirma en la nube que el endpoint sirve la versión nueva y que el registro de predicciones funciona |
