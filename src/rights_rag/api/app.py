"""FastAPI application factory."""

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from rights_rag import __version__
from rights_rag.api.routes import router
from rights_rag.api.ui import router as ui_router
from rights_rag.config import get_settings
from rights_rag.web import STATIC_DIR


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
    application.include_router(ui_router)
    if STATIC_DIR.is_dir():
        application.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    application.state.settings = settings
    return application


app = create_app()


def run(*, host: str | None = None, port: int | None = None, reload: bool | None = None) -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "rights_rag.api.app:app",
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=settings.app_env == "development" if reload is None else reload,
    )
