# Guion de la sustentación en video (máximo 12 minutos)

Grabación de pantalla con explicación en voz. Tener abiertas de antemano estas pestañas:

1. El repositorio en GitHub (README).
2. La pestaña **Actions** del repositorio.
3. El portal de Azure en **Storage account → Contenedores → mlops**.
4. El portal de Azure en **Container Apps** (`mnist-onnx-dev` y `mnist-onnx-prod`).
5. Los endpoints dev y prod en el navegador.
6. VS Code con el repositorio, en la rama `dev`.

---

## Parte 1. Explicación de la entrega (5-6 min, 20 %)

| Tiempo | Qué mostrar | Qué decir (idea principal) |
|---|---|---|
| 0:00–0:40 | README: título y tabla de endpoints | "Construí un sistema que despliega automáticamente un modelo ONNX. Cada push a dev o prod prueba el modelo y actualiza su endpoint en Azure Container Apps." |
| 0:40–1:30 | README → diagrama de arquitectura | Recorrer el diagrama: GitHub → Actions (test, build/promote, smoke-test) → Blob Storage, Container Registry, Container Apps dev y prod. |
| 1:30–2:30 | **Modelo:** `config/modelo.env`, `.gitignore` y el contenedor `mlops` → carpeta `modelos/` | "El modelo es MNIST del ONNX Model Zoo. No está en el repositorio (`.gitignore` excluye `*.onnx`). Solo está esta referencia `MODELO_URI` al almacenamiento de Azure. Ahí hay dos versiones: mnist-8, que es la de producción, y mnist-12, que es la nueva." |
| 2:30–3:10 | **Ramas:** selector de ramas en GitHub (`dev`, `prod`) | "dev es para probar y prod para los usuarios. Cada rama tiene su propia Container App y su propia URL." |
| 3:10–4:00 | **Workflow:** `.github/workflows/ci-cd.yml` | Mostrar `on: push: branches: [dev, prod]`, los 3 jobs, `SERVICIO: mnist-onnx-${{ github.ref_name }}` y la autenticación sin contraseñas (OIDC). |
| 4:00–4:50 | **Datos de prueba y pruebas:** contenedor `mlops` → `datos/mnist_test.npz`, `scripts/descargar_artefactos.sh` y `tests/test_modelo.py` | "La etapa test descarga los datos de prueba y el modelo desde Azure Blob Storage. Las dos pruebas principales: el modelo responde con 5 imágenes definidas, y la accuracy no es menor a 0,98 ni cambia más de 1 punto frente a la referencia." |
| 4:50–5:40 | **Interfaz:** endpoint prod → dibujar un 3 y un 7 → Predecir | Señalar la cabecera verde PROD, el modelo mnist-8 v1.0.0, el dígito y la barra de probabilidades. |
| 5:40–6:00 | **Predicciones:** contenedor `mlops` → `predicciones/predicciones_prod.txt` → descargar o ver | "Cada predicción agrega una línea con fecha, entorno, modelo, resultado y confianza." Mostrar las líneas recién creadas. |

## Parte 2. Ejecución del pipeline (4-5 min, 20 %)

Demostración: **desplegar un modelo nuevo** (mnist-12, v2.0.0) primero en dev y luego en prod.

| Tiempo | Qué hacer | Qué decir |
|---|---|---|
| 6:00–6:40 | En VS Code, rama `dev`, editar `config/modelo.env`: `MODELO_NOMBRE=mnist-12`, `MODELO_VERSION=2.0.0` y `MODELO_URI=.../mnist-12.onnx`. Luego `git commit -am "Desplegar modelo mnist-12 v2.0.0"` y `git push origin dev` | "Voy a desplegar un modelo nuevo. Solo cambio la referencia y hago push." |
| 6:40–7:30 | GitHub → **Actions** → la ejecución nueva → job **test** | Mostrar el paso "Descargar modelo ONNX y datos de prueba desde Blob Storage" y el paso de pytest con todas las pruebas en verde. Abrir el **resumen** con la tabla de métricas. |
| *(pausar la grabación mientras corre, si se desea)* | | |
| 7:30–8:20 | Job **build/promote** | Mostrar: descarga del modelo, `docker build`, push a Azure Container Registry, `az containerapp update` y la URL publicada en el resumen. |
| 8:20–8:50 | Job **smoke-test** | "Verifica que el endpoint ya sirve la versión 2.0.0 y que la predicción quedó en el .txt." |
| 8:50–9:30 | Abrir el **endpoint dev** y refrescar | La cabecera DEV ahora dice **mnist-12 v2.0.0**. Dibujar un dígito y predecir. |
| 9:30–10:30 | Promover a producción: `git checkout prod`, `git merge dev`, `git push origin prod`, y mostrar la nueva ejecución en Actions (se puede pausar) | "Como funcionó en dev, lo promuevo a prod con un merge. El mismo pipeline corre para la rama prod." |
| 10:30–11:15 | Endpoint **prod** actualizado (mnist-12 v2.0.0), una predicción, y `predicciones_prod.txt` con la línea nueva del modelo v2.0.0 | "Los usuarios de producción ya usan el modelo nuevo, sin ningún paso manual." |
| 11:15–11:45 | Cierre | "En resumen: el modelo y los datos viven en Azure Blob Storage, cada push a dev o prod prueba y despliega automáticamente, y todas las predicciones quedan registradas para monitoreo." |

## Consejos

- Antes de grabar, haz 2 o 3 predicciones en cada endpoint para que los `.txt` tengan contenido.
- La primera llamada a un endpoint puede tardar unos segundos (Container Apps arranca desde cero réplicas). Abre los endpoints un minuto antes de grabar.
- Si quieres mostrar que el sistema **bloquea un modelo malo**: en `dev` pon `ACCURACY_MINIMA=0.995`, haz push y muestra la etapa test en rojo y el endpoint sin cambios. Luego revierte el cambio. Es opcional, pero suma en "viabilidad".
