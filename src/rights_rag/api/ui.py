"""HTML entry point for the bilingual interactive demo."""

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from rights_rag.web import INDEX_PATH

router = APIRouter()


@router.get("/", include_in_schema=False)
def demo_home() -> FileResponse:
    if not INDEX_PATH.is_file():
        raise HTTPException(status_code=500, detail="demo UI assets are missing")
    return FileResponse(INDEX_PATH, media_type="text/html; charset=utf-8")
