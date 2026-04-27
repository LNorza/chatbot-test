#!/usr/bin/env bash
# =============================================================================
# start-dev.sh — Servidor en modo DESARROLLO
#
# Equivalente a `npm run dev` en proyectos Node/Next.
#
# Diferencias respecto a producción:
#   --reload   → reinicia el servidor automáticamente al guardar cualquier .py
#   --host     → solo escucha en localhost (no expuesto en red local)
#   log-level  → "debug" para ver más detalle en consola
#
# Uso:
#   cd backend
#   source venv/bin/activate
#   bash start-dev.sh
# =============================================================================

set -euo pipefail

echo "Iniciando servidor en modo desarrollo → http://127.0.0.1:8000"
echo "Swagger UI disponible en → http://127.0.0.1:8000/docs"
echo ""

exec uvicorn app.main:app \
  --reload \
  --host 127.0.0.1 \
  --port 8000 \
  --log-level debug
