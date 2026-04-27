"""Endpoints HTTP de la API.

Los handlers son deliberadamente delgados: validan la entrada, delegan al
IndexingService y traducen las excepciones tipadas a HTTPException.
La lógica de negocio vive en services/indexing.py.
"""

import asyncio
import json
from pathlib import Path
import logging
import shutil

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse

from ..core.config import settings
from ..schemas import (
    ChatRequest,
    ChatResponse,
    DocumentIndexResult,
    IndexResponse,
    TestOllamaRequest,
    UploadResponse,
)
from ..services.indexing import (
    IndexNotReadyError,
    IndexingError,
    IndexingService,
    NoIndexableDocumentsError,
)


router = APIRouter()
logger = logging.getLogger("uvicorn.error")


def get_indexing_service(request: Request) -> IndexingService:
    return request.app.state.indexing_service


@router.get("/")
def health_check():
    return {"status": "ok"}


# ── Subida de documentos ───────────────────────────────────────────────────────

@router.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """Guarda un PDF en backend/docs/. Solo acepta archivos .pdf."""
    filename = Path(file.filename or "").name
    if not filename:
        raise HTTPException(status_code=400, detail="Nombre de archivo inválido")
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos PDF")

    settings.docs_dir.mkdir(parents=True, exist_ok=True)
    destination = settings.docs_dir / filename

    with destination.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return UploadResponse(
        message="Documento subido correctamente",
        filename=filename,
        saved_path=str(destination),
    )


# ── Indexación ────────────────────────────────────────────────────────────────

@router.post("/index", response_model=IndexResponse)
async def index_documents(request: Request):
    """Indexa todos los PDFs en backend/docs/, omitiendo los no modificados."""
    service = get_indexing_service(request)
    logger.info("POST /index received")

    try:
        result = await run_in_threadpool(service.index_documents)
    except NoIndexableDocumentsError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except IndexingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return IndexResponse(
        message="Documentos indexados correctamente",
        indexed_count=result.indexed_count,
        skipped_count=result.skipped_count,
        failed_count=result.failed_count,
        removed_count=result.removed_count,
        chunks_count=result.chunks_count,
        reset_collection=result.reset_collection,
        query_engine_ready=result.query_engine_ready,
        query_engine_error=result.query_engine_error,
        documents=[
            DocumentIndexResult(
                filename=doc.filename,
                status=doc.status,
                chunks_count=doc.chunks_count,
                detail=doc.detail,
            )
            for doc in result.documents
        ],
    )


# ── Chat (respuesta completa) ─────────────────────────────────────────────────

@router.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, request: Request):
    """Responde una pregunta usando los documentos indexados (respuesta completa)."""
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Falta el campo 'question'")

    service = get_indexing_service(request)
    logger.info("POST /chat received: %s", question)

    try:
        answer = await run_in_threadpool(service.query, question)
    except IndexNotReadyError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except IndexingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return ChatResponse(answer=answer)


# ── Chat en streaming (SSE) ───────────────────────────────────────────────────

@router.post("/chat/stream")
async def chat_stream(payload: ChatRequest, request: Request):
    """Responde en streaming via Server-Sent Events (SSE).

    Cada token llega al cliente en cuanto el LLM lo genera, eliminando la
    espera de 10+ segundos para respuestas completas.

    Formato de cada evento:
        data: {"token": "..."}\n\n
    Evento final:
        data: [DONE]\n\n
    Evento de error:
        data: {"error": "..."}\n\n
    """
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Falta el campo 'question'")

    service = get_indexing_service(request)
    logger.info("POST /chat/stream received: %s", question)

    # Validar que el índice esté listo antes de abrir el stream.
    # Si no está listo aquí, el cliente recibe un 400 normal en lugar de un
    # stream vacío con error embebido, lo cual es más fácil de manejar.
    if service.retriever is None:
        detail = service.query_engine_error or "Primero indexa los documentos usando /index"
        raise HTTPException(status_code=400, detail=detail)

    async def event_stream():
        """Genera eventos SSE consumiendo el generador síncrono del servicio.

        stream_query() es síncrono porque la librería Ollama lo es. Se itera
        con run_in_executor para que cada next() no bloquee el event loop.
        """
        loop = asyncio.get_running_loop()
        gen = service.stream_query(question)
        sentinel = object()

        def _next():
            try:
                return next(gen)
            except StopIteration:
                return sentinel

        try:
            while True:
                token = await loop.run_in_executor(None, _next)
                if token is sentinel:
                    break
                yield f"data: {json.dumps({'token': token})}\n\n"
        except Exception as error:
            logger.error("Streaming error: %s", error)
            yield f"data: {json.dumps({'error': str(error)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            # Evitar que proxies y navegadores acumulen el stream en buffer.
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


# ── Prueba directa de Ollama ──────────────────────────────────────────────────

@router.post("/test-ollama", response_model=ChatResponse)
async def test_ollama(payload: TestOllamaRequest, request: Request):
    """Llama al LLM sin contexto de documentos. Útil para verificar que Ollama responde."""
    question = (payload.question or "Di hola en español").strip()
    service = get_indexing_service(request)

    try:
        answer = await run_in_threadpool(service.complete, question)
    except IndexingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error

    return ChatResponse(answer=answer)
