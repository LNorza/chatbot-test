#!/usr/bin/env bash
# =============================================================================
# start.sh — Servidor en modo PRODUCCIÓN
#
# Equivalente a `npm start` o `next start` en proyectos Node/Next.
#
# Usa Gunicorn como process manager (monitorea el proceso y lo reinicia si
# cae) con Uvicorn como worker async (maneja las peticiones HTTP reales).
#
# Por qué 1 solo worker:
#   El IndexingService carga el LLM de Ollama y el modelo de embeddings en
#   RAM. Con múltiples workers, cada uno cargaría su propia copia del modelo,
#   agotando la memoria rápidamente. 1 worker es suficiente para un prototipo.
#
# Uso:
#   cd backend
#   source venv/bin/activate
#   bash start.sh
#
# Variables de entorno opcionales (sobreescriben los defaults de config.py):
#   OLLAMA_LLM_MODEL=qwen2.5:7b
#   EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
#   OLLAMA_NUM_PREDICT=128
#   OLLAMA_TEMPERATURE=0.1
#   MAX_CONTEXT_CHARS=2400
#   SIMILARITY_TOP_K=2
# =============================================================================

set -euo pipefail  # salir si cualquier comando falla

HOST="${HOST:-0.0.0.0}"   # escucha en todas las interfaces (accesible en red local)
PORT="${PORT:-8000}"

echo "Iniciando servidor en modo producción → http://${HOST}:${PORT}"

exec gunicorn app.main:app \
  --worker-class uvicorn.workers.UvicornWorker \
  --workers 1 \
  --bind "${HOST}:${PORT}" \
  --access-logfile - \
  --error-logfile - \
  --log-level info
