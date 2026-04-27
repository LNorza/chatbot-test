from pydantic import BaseModel


class UploadResponse(BaseModel):
    message: str
    filename: str
    saved_path: str


class ChatRequest(BaseModel):
    question: str


class ChatResponse(BaseModel):
    answer: str


class TestOllamaRequest(BaseModel):
    question: str | None = None


class DocumentIndexResult(BaseModel):
    filename: str
    status: str
    chunks_count: int = 0
    detail: str | None = None


class IndexResponse(BaseModel):
    message: str
    indexed_count: int
    skipped_count: int
    failed_count: int
    removed_count: int
    chunks_count: int
    reset_collection: bool
    query_engine_ready: bool
    query_engine_error: str | None = None
    documents: list[DocumentIndexResult]
