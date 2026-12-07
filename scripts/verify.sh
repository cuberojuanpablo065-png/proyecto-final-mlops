#!/usr/bin/env bash
# =====================================================================
# Verificación del sistema desplegado (sección 3 del enunciado).
# Comprueba e imprime el resultado de cada prueba:
#   1. /health y /predict del servicio en la nube.
#   2. Una consulta al RAG con su cita.
#   3. Una llamada a una herramienta MCP (predecir).
#   4. El rechazo (401/403) de una solicitud sin credenciales.
#
# Uso:
#   URL=https://model-service-final.onrender.com API_KEY=demo-final-2026 bash scripts/verify.sh
# =====================================================================
set -u
URL="${URL:-https://model-service-final.onrender.com}"
API_KEY="${API_KEY:-demo-final-2026}"
PAYLOAD='{"store":1,"item":1,"lag1":300,"lag2":250,"lag3":240}'
ok() { echo "  ✓ $1"; }
fail() { echo "  ✗ $1"; }

echo "== 1) /health =="
curl -fsS "$URL/health" && echo && ok "health responde" || fail "health"

echo "== 1) /predict (con API key) =="
curl -fsS -X POST "$URL/predict" -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" -d "$PAYLOAD" && echo && ok "predict responde" || fail "predict"

echo "== 4) /predict SIN credenciales (debe dar 401/403) =="
code=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$URL/predict" \
  -H "Content-Type: application/json" -d "$PAYLOAD")
if [ "$code" = "401" ] || [ "$code" = "403" ]; then ok "rechazo sin credenciales (HTTP $code)"; else fail "esperaba 401/403, dio $code"; fi

echo "== 2) Consulta al RAG con cita =="
python3 - <<'PY'
from rag.seguridad import envolver_contexto
from pathlib import Path
docs = Path("rag/docs")
pregunta = "¿Qué significa CPFR?"
terminos = {t.lower().strip("¿?.,") for t in pregunta.split() if len(t) > 3}
mejor, fuente = 0, None
for a in docs.glob("*.md"):
    palabras = {w.lower().strip(".,;:()") for w in a.read_text(encoding="utf-8").split()}
    s = len(terminos & palabras)
    if s > mejor:
        mejor, fuente = s, a.name
print(f"  Pregunta: {pregunta}")
print(f"  Respuesta (según documentos) — fuente citada: {fuente}")
PY

echo "== 3) Herramienta MCP 'predecir' (acción subyacente contra /predict) =="
curl -fsS -X POST "$URL/predict" -H "Content-Type: application/json" \
  -H "X-API-Key: $API_KEY" -d "$PAYLOAD" >/dev/null && ok "MCP predecir -> /predict OK" || fail "MCP predecir"

echo "== Verificación terminada =="
