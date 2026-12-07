# Proyecto final MLOps — Predicción de aumento de demanda (retail)

Sistema MLOps de extremo a extremo: un modelo que predice, para cada par
**(tienda, ítem)**, si las **ventas aumentarán el próximo período** respecto al
anterior (clasificación binaria), servido por una API en la nube, con
CI/CD, monitoreo, reentrenamiento, seguridad y una capa de LLMOps (RAG + MCP).

> **Curso:** BCD4205 Gestión de Tecnología Digital (MLOps) — Universidad ULEAD
> **Estudiante:** Juan Pablo Cubero Torres
> **Problema aprobado:** predecir el alza de demanda por (tienda, ítem) usando
> solo rezagos históricos de ventas. **Usuario:** planificación de demanda /
> reabastecimiento (CPFR). **Métrica:** F1 de la clase positiva, umbral ≥ 0.60.

---

## Datos

**Fuente:** Store Item Demand Forecasting Challenge (Kaggle) —
<https://www.kaggle.com/c/demand-forecasting-kernels-only/data>.
5 años de ventas diarias (2013–2017), 10 tiendas × 50 ítems
(`date, store, item, sales`). El archivo `data/external/train.csv` se versiona
con **DVC** (no se sube a Git).

La ingesta agrega las ventas a nivel semanal por (tienda, ítem) y construye un
panel con rezagos históricos y el objetivo binario (`sales > lag1`).

- **Features numéricas:** `lag1, lag2, lag3, delta_prev, pct_prev`.
- **Features categóricas:** `store, item`.
- **Sin fuga:** las ventas del período a predecir (`sales`) nunca son feature;
  el preprocesamiento se ajusta solo con train (ColumnTransformer dentro del
  Pipeline). **División temporal:** train años ≤ 2016, test 2017.

**Resultado del modelo (Random Forest optimizado, test 2017):**
F1 = 0.613 · ROC-AUC = 0.644 · precision = 0.612 · recall = 0.614.
Selección por **validación cruzada** (no por el test).

---

## Arquitectura

```mermaid
flowchart TB
    subgraph CICD [CI/CD - GitHub Actions]
      PR[Pull Request] --> CI[ci.yml: ruff, pytest-cov, datos, umbral, build, analisis estatico]
      CI --> M[merge a main]
      M --> CD[cd.yml: publica imagenes GHCR + deploy staging]
      CD -->|aprobacion| PROD[deploy production + rollback]
    end
    subgraph Nube [Servicios en la nube - HTTPS]
      cli[Cliente / MCP] --> api[model-service<br/>/health /predict /metrics /model-card]
      cli --> llm[llm-service<br/>/explain /metrics]
      llm --> api
      api --> rel[(GitHub Release:<br/>modelo champion)]
      api --> db[(SQLite: predicciones)]
    end
    subgraph K8s [Kubernetes - kind/minikube]
      svc[Service] --> r1[pod modelo 1]
      svc --> r2[pod modelo 2]
      hpa[HPA CPU] -.escala.-> svc
      rag[servicio RAG] --> vdb[(Base vectorial)]
      rag --> llm
    end
    subgraph Mant [Monitoreo y reentrenamiento]
      mon[monitor.yml schedule: /metrics + drift PSI] -->|alerta| iss[GitHub Issue]
      re[retrain.yml: QA gates champion/challenger] --> rel
    end
    mcp[Servidor MCP<br/>predecir / consultar_documentos] --> api
    mcp --> rag
```

---

## Cómo levantar el sistema

### 1. Pipeline y modelo (local)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# colocar train.csv en data/external/ (ver "Datos") y:
dvc repro            # ingest -> preparar -> entrenar -> evaluar
pytest               # pruebas (datos, fuga, API, seguridad, labs, ...)
```

### 2. Servicios con Docker Compose
```bash
cp .env.example .env         # OPENAI_API_KEY (o LLM_MOCK=true), API_KEY, etc.
docker compose up --build
# API:  http://localhost:8000/docs    LLM: http://localhost:8001/health
```

### 3. Kubernetes (clúster local)
```bash
kind create cluster
kubectl apply -f k8s/
kubectl get pods,svc,hpa
# resiliencia + rollback: scripts/k8s_pruebas.sh
```

### 4. Verificación del sistema
```bash
bash scripts/verify.sh       # /health, /predict, RAG con cita, MCP, 401/403 sin credenciales
```

---

## Endpoints principales (model-service)

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/health` | Estado del servicio y del modelo |
| GET | `/model-info` | Versión y métricas reales del modelo |
| GET | `/model-card` | Model Card autogenerada (B.12) |
| GET | `/metrics` | Métricas operativas (solicitudes, errores, latencia, distribución) |
| POST | `/predict` | Predicción de un registro (API key + límite de tasa) |
| POST | `/predict/batch` | Lote (máx. 500) |
| WS | `/ws/predict` | Predicciones por WebSocket |

Ejemplo:
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" \
  -d '{"store":1,"item":1,"lag1":300,"lag2":250,"lag3":240}'
```

---

## Recursos en la nube

| Recurso | Tipo | URL |
|---|---|---|
| model-service (producción) | Render (Docker) | _(completar)_ |
| model-service (staging) | Render (Docker) | _(completar)_ |
| llm-service | Render (Docker) | _(completar)_ |
| Imágenes | GHCR | `ghcr.io/cuberojuanpablo065-png/model-service`, `.../llm-service` |
| Modelo champion | GitHub Release | `modelo-v1.0.0` (asset `model.joblib`) |

---

## Mapeo a la rúbrica

**Parte A:** A.1 `config/business.yaml`, `src/`, `dvc.yaml` · A.2 ramas/PR + MLflow +
hash SHA-256 + tags · A.3 `app/` (FastAPI, WebSocket) + `llm_service/` · A.4
`Dockerfile.*`, `docker-compose.yml`, GHCR, Render · A.5 `.github/workflows/ci.yml`,
`cd.yml` · A.6 `/metrics`, `config/drift.yaml`, `monitor.yml`, `retrain.yml`,
`config/qa_gates.yaml` · A.7 Bandit/pip-audit/Trivy, ZAP, API key, límite de tasa,
HTTPS, SHA-256, Locust, Nginx · A.8 tablero + este diagrama.

**Parte B:** B.1–B.3 `k8s/` · B.4–B.6 `rag/` · B.7–B.9 `eval/`, `/feedback` ·
B.10 `mcp_server/` · B.11 `labs/` (atención, LoRA) · B.12–B.15 `/model-card`,
`app/privacidad.py`, `config/governance.yaml`, `config/data_processing.yaml`.

Tag de la versión estable: **`v1.0.0`**.
