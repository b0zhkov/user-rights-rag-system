"""FastAPI application factory."""

from fastapi import FastAPI

from rights_rag import __version__
from rights_rag.api.routes import router
from rights_rag.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    application = FastAPI(
        title="Rights & Obligations of Bulgarian and EU Citizens",
        description=(
            "Bilingual RAG assistant that answers everyday legal questions with "
            "rights, obligations, deadlines, and verified citations."
        ),
        version=__version__,
    )
    application.include_router(router)
    application.state.settings = settings
    return application


app = create_app()


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "rights_rag.api.app:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.app_env == "development",
    )
