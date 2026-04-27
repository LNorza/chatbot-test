"""Servicio central de indexación y consulta de documentos.

Responsabilidades:
- Gestionar el ciclo de vida del LLM, embeddings y Chroma.
- Indexar PDFs nuevos o modificados, omitiendo los que no cambiaron.
- Responder preguntas usando los chunks recuperados como contexto.
- Exponer stream_query() para streaming token a token via SSE.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
import hashlib
import json
import logging
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Generator

import chromadb
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.chroma import ChromaVectorStore

from ..core.config import Settings
from .pdf_text import ExtractedPage, extract_pdf_pages


# Versión del extractor de texto. Al cambiarla se fuerza la re-indexación
# de todos los documentos en el próximo POST /index.
TEXT_EXTRACTOR_VERSION = "pdf_text_v2"

logger = logging.getLogger("uvicorn.error")


# ── Excepciones tipadas ────────────────────────────────────────────────────────

class IndexingError(Exception):
    """Error genérico durante indexación o consulta."""


class IndexNotReadyError(IndexingError):
    """Se intenta consultar antes de que el índice esté listo."""


class NoIndexableDocumentsError(IndexingError):
    """No hay PDFs válidos para indexar."""


# ── Estructuras de resultado ───────────────────────────────────────────────────

@dataclass
class DocumentResult:
    filename: str
    status: str          # "indexed" | "skipped" | "failed" | "removed"
    chunks_count: int = 0
    detail: str | None = None


@dataclass
class IndexResult:
    indexed_count: int = 0
    skipped_count: int = 0
    failed_count: int = 0
    removed_count: int = 0
    chunks_count: int = 0
    reset_collection: bool = False
    query_engine_ready: bool = False
    query_engine_error: str | None = None
    documents: list[DocumentResult] = field(default_factory=list)


# ── Servicio principal ─────────────────────────────────────────────────────────

class IndexingService:
    """Orquesta el pipeline completo: PDF → embeddings → Chroma → respuesta."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

        # Todos los recursos pesados se inicializan en startup() para que el
        # constructor sea barato y no lance excepciones al importar.
        self.llm: Ollama | None = None
        self.embed_model: HuggingFaceEmbedding | None = None
        self.chroma_client: chromadb.ClientAPI | None = None
        self.chroma_collection: chromadb.Collection | None = None
        self.vector_store: ChromaVectorStore | None = None
        self.index: VectorStoreIndex | None = None
        self.retriever: Any | None = None
        self.query_engine: Any | None = None
        self.query_engine_error: str | None = None

    # ── Inicialización ─────────────────────────────────────────────────────────

    def startup(self) -> None:
        """Carga modelos y conecta a Chroma. Se llama una vez desde lifespan."""
        self._ensure_directories()

        # El modelo de embeddings (HuggingFace) se descarga la primera vez
        # y queda en caché local; las llamadas siguientes son rápidas.
        self.embed_model = HuggingFaceEmbedding(
            model_name=self.settings.embedding_model,
        )

        # El LLM se conecta al servidor Ollama local.
        self.llm = Ollama(
            model=self.settings.llm_model,
            request_timeout=self.settings.llm_request_timeout,
            temperature=self.settings.llm_temperature,
            additional_kwargs={"num_predict": self.settings.llm_num_predict},
            keep_alive=self.settings.llm_keep_alive,
        )

        self.chroma_client = chromadb.PersistentClient(
            path=str(self.settings.chroma_dir),
        )
        self._load_collection()

        # Si ya hay datos en Chroma, reconstruye el query engine para que
        # /chat funcione inmediatamente tras un reinicio del servidor.
        self.refresh_query_engine()

        # Warm-up: fuerza la carga de modelos en memoria ahora, no en la
        # primera petición del usuario.
        self._warmup()

    def _warmup(self) -> None:
        """Calienta el modelo de embeddings y el LLM de Ollama.

        Ollama carga los pesos en RAM/VRAM de forma lazy: sin este warm-up,
        la primera pregunta del usuario pagaría el costo de carga (15-50 s).
        Aquí lo pagamos una sola vez al arrancar el servidor.
        """
        if self.embed_model is None or self.llm is None:
            return

        try:
            logger.info("Warm-up: inicializando modelo de embeddings...")
            self.embed_model.get_text_embedding("warm up")
            logger.info("Warm-up: cargando LLM '%s' en Ollama (puede tardar)...", self.settings.llm_model)
            self.llm.complete("hola")
            logger.info("Warm-up completo — la primera pregunta será rápida")
        except Exception as error:
            # No es fatal: el servidor arranca igual. Solo la primera pregunta
            # será lenta si Ollama no estaba disponible al arrancar.
            logger.warning("Warm-up falló (no crítico): %s", error)

    def _ensure_started(self) -> None:
        """Llama a startup() si los recursos no han sido inicializados."""
        if (
            self.llm is None
            or self.embed_model is None
            or self.chroma_client is None
            or self.chroma_collection is None
            or self.vector_store is None
        ):
            self.startup()

    def _ensure_started_dependencies(self) -> None:
        if self.llm is None or self.embed_model is None:
            raise IndexingError("Las dependencias de indexación no están inicializadas")

    def _ensure_directories(self) -> None:
        self.settings.docs_dir.mkdir(parents=True, exist_ok=True)
        self.settings.text_cache_dir.mkdir(parents=True, exist_ok=True)
        self.settings.chroma_dir.mkdir(parents=True, exist_ok=True)

    # ── Gestión de la colección Chroma ─────────────────────────────────────────

    def _load_collection(self) -> None:
        """Obtiene o crea la colección Chroma y envuelve su vector store."""
        if self.chroma_client is None:
            raise IndexingError("Chroma client is not initialized")

        self.chroma_collection = self.chroma_client.get_or_create_collection(
            self.settings.chroma_collection_name,
        )
        self.vector_store = ChromaVectorStore(
            chroma_collection=self.chroma_collection,
        )

    def _reset_collection(self) -> None:
        """Borra y recrea la colección Chroma.

        Se usa para limpiar una colección corrupta (p. ej., indexada con bytes
        crudos de PDF) antes de la primera indexación limpia.
        """
        if self.chroma_client is None:
            raise IndexingError("Chroma client is not initialized")

        try:
            self.chroma_client.delete_collection(self.settings.chroma_collection_name)
        except Exception:
            pass  # Si no existe, no hay nada que borrar.

        self._load_collection()
        self.index = None
        self.retriever = None
        self.query_engine = None
        self.query_engine_error = None

    # ── Manifest (caché de indexación) ────────────────────────────────────────

    def _load_manifest(self) -> dict[str, Any]:
        """Lee el manifest JSON o devuelve estructura vacía si no existe."""
        if not self.settings.manifest_path.exists():
            return {"documents": {}}
        with self.settings.manifest_path.open("r", encoding="utf-8") as file:
            return json.load(file)

    def _save_manifest(self, manifest: dict[str, Any]) -> None:
        """Guarda el manifest de forma atómica usando un archivo temporal."""
        self.settings.cache_dir.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=self.settings.cache_dir,
            delete=False,
        ) as temp_file:
            json.dump(manifest, temp_file, ensure_ascii=False, indent=2)
            temp_file.write("\n")
            temp_path = Path(temp_file.name)
        # replace() es atómica en la mayoría de sistemas de archivos.
        temp_path.replace(self.settings.manifest_path)

    # ── Query engine ──────────────────────────────────────────────────────────

    def refresh_query_engine(self) -> None:
        """Reconstruye el retriever desde la colección Chroma actual.

        Se llama después de cada indexación y al arrancar si hay datos.
        No levanta excepción: si falla, almacena el error en query_engine_error
        para que /chat pueda reportarlo correctamente.
        """
        self._ensure_started_dependencies()

        # Sin datos no se puede construir el índice.
        coleccion_vacia = (
            self.chroma_collection is None
            or self.vector_store is None
            or self.chroma_collection.count() == 0
        )
        manifest_ausente = not self.settings.manifest_path.exists()

        if coleccion_vacia or manifest_ausente:
            self.index = None
            self.retriever = None
            self.query_engine = None
            self.query_engine_error = None
            return

        try:
            self.index = VectorStoreIndex.from_vector_store(
                self.vector_store,
                embed_model=self.embed_model,
            )
            self.retriever = self.index.as_retriever(
                similarity_top_k=self.settings.similarity_top_k,
            )
            self.query_engine = self.retriever
            self.query_engine_error = None
        except Exception as error:
            self.index = None
            self.retriever = None
            self.query_engine = None
            self.query_engine_error = str(error)

    # ── Indexación ────────────────────────────────────────────────────────────

    def index_documents(self) -> IndexResult:
        """Indexa todos los PDFs en docs_dir, saltando los no modificados.

        Lógica de salto: un PDF se omite si su SHA-256 y TEXT_EXTRACTOR_VERSION
        coinciden con los registrados en el manifest.
        """
        self._ensure_started()

        if self.chroma_collection is None or self.vector_store is None:
            raise IndexingError("Vector store is not initialized")

        pdf_paths = sorted(self.settings.docs_dir.glob("*.pdf"))
        if not pdf_paths:
            raise NoIndexableDocumentsError("No hay documentos PDF para indexar")

        logger.info("Index request received: %s PDF(s) found", len(pdf_paths))
        result = IndexResult()
        manifest = self._load_manifest()
        manifest_documents = manifest.setdefault("documents", {})

        # Si hay chunks en Chroma pero no hay manifest, la colección es inválida
        # (generada con el extractor antiguo). Se limpia antes de re-indexar.
        if not self.settings.manifest_path.exists() and self.chroma_collection.count() > 0:
            self._reset_collection()
            result.reset_collection = True

        # Eliminar de Chroma y del manifest los PDFs que ya no existen en disco.
        current_filenames = {path.name for path in pdf_paths}
        for filename in list(manifest_documents):
            if filename not in current_filenames:
                self._delete_document_chunks(filename)
                manifest_documents.pop(filename, None)
                result.removed_count += 1
                result.documents.append(
                    DocumentResult(
                        filename=filename,
                        status="removed",
                        detail="PDF no longer exists in docs directory",
                    )
                )

        # Procesar cada PDF: saltar, re-indexar o indexar por primera vez.
        for pdf_path in pdf_paths:
            document_hash = hash_file(pdf_path)
            manifest_entry = manifest_documents.get(pdf_path.name)

            # Saltar si el hash y la versión del extractor coinciden.
            if (
                manifest_entry
                and manifest_entry.get("hash") == document_hash
                and manifest_entry.get("extractor_version") == TEXT_EXTRACTOR_VERSION
            ):
                chunks_count = int(manifest_entry.get("chunks_count", 0))
                result.skipped_count += 1
                result.documents.append(
                    DocumentResult(
                        filename=pdf_path.name,
                        status="skipped",
                        chunks_count=chunks_count,
                        detail="Document unchanged",
                    )
                )
                continue

            # Indexar (o re-indexar si el PDF cambió).
            try:
                if manifest_entry:
                    # Borrar chunks del hash anterior antes de insertar los nuevos.
                    self._delete_document_chunks(pdf_path.name)
                    manifest_documents.pop(pdf_path.name, None)

                pages = extract_pdf_pages(pdf_path)
                if not pages:
                    raise NoIndexableDocumentsError("PDF has no extractable text")

                cache_path = self._write_text_cache(document_hash, pages)
                nodes = self._build_nodes(pdf_path.name, document_hash, pages)

                storage_context = StorageContext.from_defaults(vector_store=self.vector_store)
                VectorStoreIndex(nodes, storage_context=storage_context, embed_model=self.embed_model)

                manifest_documents[pdf_path.name] = {
                    "hash": document_hash,
                    "extractor_version": TEXT_EXTRACTOR_VERSION,
                    "text_cache_path": str(cache_path),
                    "chunks_count": len(nodes),
                    "indexed_at": datetime.now(UTC).isoformat(),
                }

                result.indexed_count += 1
                result.chunks_count += len(nodes)
                result.documents.append(
                    DocumentResult(filename=pdf_path.name, status="indexed", chunks_count=len(nodes))
                )

            except Exception as error:
                # Un PDF con error no detiene el batch; se reporta como fallido.
                result.failed_count += 1
                result.documents.append(
                    DocumentResult(filename=pdf_path.name, status="failed", detail=str(error))
                )

        self._save_manifest(manifest)
        self.refresh_query_engine()
        result.query_engine_ready = self.query_engine is not None
        result.query_engine_error = self.query_engine_error

        if self.chroma_collection.count() == 0:
            raise NoIndexableDocumentsError("No se pudo indexar ningún documento")

        logger.info(
            "Index request finished: indexed=%s skipped=%s failed=%s chunks=%s query_ready=%s",
            result.indexed_count,
            result.skipped_count,
            result.failed_count,
            result.chunks_count,
            result.query_engine_ready,
        )
        return result

    # ── Consulta (respuesta completa) ─────────────────────────────────────────

    def query(self, question: str) -> str:
        """Recupera contexto y genera una respuesta completa (bloqueante)."""
        self._ensure_started()

        if self.retriever is None:
            error = self.query_engine_error or "Primero indexa los documentos usando /index"
            raise IndexNotReadyError(error)

        if self.llm is None:
            raise IndexingError("LLM is not initialized")

        try:
            logger.info("Chat query started: %s", question)
            nodes = self.retriever.retrieve(question)
            prompt = self._build_chat_prompt(question, nodes)
            response = self.llm.complete(prompt)
            logger.info("Chat query finished")
            return str(response)
        except Exception as error:
            raise IndexingError(str(error)) from error

    # ── Consulta en streaming ─────────────────────────────────────────────────

    def stream_query(self, question: str) -> Generator[str, None, None]:
        """Recupera contexto y genera tokens del LLM uno a uno.

        Generador síncrono — el route handler lo consume desde un thread pool
        (run_in_executor) para no bloquear el event loop de asyncio.
        Usar este método en lugar de query() cuando se requiere streaming SSE.
        """
        self._ensure_started()

        if self.retriever is None:
            error = self.query_engine_error or "Primero indexa los documentos usando /index"
            raise IndexNotReadyError(error)

        if self.llm is None:
            raise IndexingError("LLM is not initialized")

        try:
            logger.info("Streaming chat query started: %s", question)
            nodes = self.retriever.retrieve(question)
            prompt = self._build_chat_prompt(question, nodes)

            # stream_complete() devuelve un generador de CompletionResponse.
            # Cada chunk.delta contiene los tokens nuevos de esa iteración.
            for chunk in self.llm.stream_complete(prompt):
                if chunk.delta:
                    yield chunk.delta

            logger.info("Streaming chat query finished")
        except (IndexNotReadyError, IndexingError):
            raise
        except Exception as error:
            raise IndexingError(str(error)) from error

    # ── Prueba directa del LLM ────────────────────────────────────────────────

    def complete(self, question: str) -> str:
        """Llama al LLM directamente sin recuperar contexto (para pruebas)."""
        self._ensure_started()

        if self.llm is None:
            raise IndexingError("LLM is not initialized")

        try:
            logger.info("Ollama test started")
            return str(self.llm.complete(question))
        except Exception as error:
            raise IndexingError(str(error)) from error

    # ── Helpers privados ──────────────────────────────────────────────────────

    def _delete_document_chunks(self, filename: str) -> None:
        """Borra todos los chunks de un documento de la colección Chroma."""
        if self.chroma_collection is None:
            return
        try:
            self.chroma_collection.delete(where={"file_name": filename})
        except Exception:
            pass

    def _write_text_cache(self, document_hash: str, pages: list[ExtractedPage]) -> Path:
        """Guarda el texto extraído en cache/text/<hash>.txt."""
        cache_path = self.settings.text_cache_dir / f"{document_hash}.txt"
        content = "\n\n".join(
            f"Page {page.page_number}\n{page.text}" for page in pages
        )
        cache_path.write_text(content, encoding="utf-8")
        return cache_path

    def _build_nodes(self, filename: str, document_hash: str, pages: list[ExtractedPage]):
        """Divide el texto en chunks y asigna metadatos de trazabilidad."""
        splitter = SentenceSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        documents = [
            Document(
                text=page.text,
                metadata={
                    "file_name": filename,
                    "document_hash": document_hash,
                    "page_number": page.page_number,
                    "source_type": "pdf_text",
                },
            )
            for page in pages
        ]
        nodes = splitter.get_nodes_from_documents(documents)

        # ID estable: permite identificar/eliminar chunks por documento y posición.
        for index, node in enumerate(nodes):
            node.id_ = f"{document_hash}:{index}"
            node.metadata.update(
                {
                    "file_name": filename,
                    "document_hash": document_hash,
                    "source_type": "pdf_text",
                }
            )

        return nodes

    def _build_chat_prompt(self, question: str, nodes) -> str:
        """Construye el prompt en español con el contexto recuperado.

        Trunca el contexto a max_context_chars para evitar exceder el context
        window del modelo y reducir la latencia de generación.
        """
        context_parts = []
        used_chars = 0

        for node_with_score in nodes:
            node = node_with_score.node
            source = node.metadata.get("file_name", "documento")
            page = node.metadata.get("page_number", "N/A")
            text = node.text.strip()
            if not text:
                continue

            part = f"Fuente: {source}, pagina {page}\n{text}"
            remaining_chars = self.settings.max_context_chars - used_chars
            if remaining_chars <= 0:
                break

            if len(part) > remaining_chars:
                # Truncar en el último espacio para no cortar palabras.
                part = part[:remaining_chars].rsplit(" ", 1)[0]

            context_parts.append(part)
            used_chars += len(part)

        context = "\n\n".join(context_parts)
        return (
            "Eres un asistente de documentos. Responde siempre en español natural, "
            "con una oración completa y sin usar otros idiomas. Usa solo el contexto. "
            "Si el contexto no contiene la respuesta, di: "
            '"No encontré esa información en el documento."\n\n'
            f"Contexto:\n{context}\n\n"
            f"Pregunta: {question}\n"
            "Respuesta:"
        )


# ── Utilidades ────────────────────────────────────────────────────────────────

def hash_file(path: Path) -> str:
    """Calcula el SHA-256 de un archivo en bloques para no cargar todo en RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
