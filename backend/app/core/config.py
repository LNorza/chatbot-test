from dataclasses import dataclass
import os
from pathlib import Path


def _get_int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    return int(value)


def _get_float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    return float(value)


@dataclass(frozen=True)
class Settings:
    # ── Directorios ────────────────────────────────────────────────────────────
    # backend_dir apunta a la raíz de backend/ resolviendo desde este archivo.
    backend_dir: Path = Path(__file__).resolve().parents[2]
    docs_dir_name: str = "docs"
    cache_dir_name: str = "cache"
    chroma_dir_name: str = "chroma_db"
    chroma_collection_name: str = "docs"

    # ── Modelo LLM (Ollama) ────────────────────────────────────────────────────
    llm_model: str = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:7b")
    # Timeout alto porque los modelos locales pueden ser lentos en hardware limitado.
    llm_request_timeout: int = _get_int_env("OLLAMA_REQUEST_TIMEOUT", 600)
    # num_predict limita los tokens de salida; mantenerlo bajo reduce la latencia.
    llm_num_predict: int = _get_int_env("OLLAMA_NUM_PREDICT", 128)
    llm_temperature: float = _get_float_env("OLLAMA_TEMPERATURE", 0.1)
    # keep_alive mantiene el modelo cargado en Ollama entre peticiones.
    llm_keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "30m")

    # ── Modelo de embeddings (HuggingFace) ────────────────────────────────────
    # bge-small-en es ligero (~130 MB) y rápido para prototipos.
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL",
        "BAAI/bge-small-en-v1.5",
    )

    # ── Parámetros de indexación y recuperación ────────────────────────────────
    chunk_size: int = 512        # tokens por chunk al dividir el texto
    chunk_overlap: int = 50      # tokens compartidos entre chunks adyacentes
    # similarity_top_k controla cuántos chunks se recuperan por pregunta.
    # Un valor bajo reduce el contexto enviado al LLM y mejora la latencia.
    similarity_top_k: int = _get_int_env("SIMILARITY_TOP_K", 2)
    # max_context_chars trunca el contexto antes de pasarlo al prompt.
    max_context_chars: int = _get_int_env("MAX_CONTEXT_CHARS", 2400)

    # ── Propiedades derivadas (paths calculados desde backend_dir) ─────────────
    @property
    def docs_dir(self) -> Path:
        return self.backend_dir / self.docs_dir_name

    @property
    def cache_dir(self) -> Path:
        return self.backend_dir / self.cache_dir_name

    @property
    def text_cache_dir(self) -> Path:
        return self.cache_dir / "text"

    @property
    def manifest_path(self) -> Path:
        return self.cache_dir / "index_manifest.json"

    @property
    def chroma_dir(self) -> Path:
        return self.backend_dir / self.chroma_dir_name


settings = Settings()
