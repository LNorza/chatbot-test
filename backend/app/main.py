from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.routes import router
from .core.config import settings
from .services.indexing import IndexingService


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Inicializa los servicios pesados una sola vez al arrancar el servidor.

    IndexingService carga el LLM de Ollama, el modelo de embeddings y el cliente
    de Chroma. Almacenarlo en app.state evita variables globales mutables y
    permite que los route handlers accedan a él via request.app.state.
    """
    indexing_service = IndexingService(settings)
    indexing_service.startup()
    app.state.indexing_service = indexing_service
    yield
    # Punto de limpieza al apagar el servidor (actualmente sin recursos que liberar).


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan)


#TODO:  - En producción, restringir allow_origins a los dominios de la app frontend desplegada.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",   # Next.js dev
            "http://127.0.0.1:3000",
            "http://localhost:5173",   # Vite dev
            "http://127.0.0.1:5173",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(router)
    return app


app = create_app()
