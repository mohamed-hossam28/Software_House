"""FastAPI entry point for Build runs and the exported frontend."""

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.run_api import create_app


app = create_app()
FRONTEND_OUT = Path(__file__).resolve().parent.parent / "frontend" / "out"

if (FRONTEND_OUT / "_next").is_dir():
    app.mount("/_next", StaticFiles(directory=FRONTEND_OUT / "_next"), name="next-assets")


@app.get("/")
def home():
    path = FRONTEND_OUT / "index.html"
    if not path.is_file():
        raise HTTPException(404, "Frontend build is unavailable")
    return FileResponse(path)


@app.get("/runs/{run_id}")
def run_page(run_id: str):
    path = FRONTEND_OUT / "runs" / "index.html"
    if not path.is_file():
        raise HTTPException(404, "Frontend build is unavailable")
    return FileResponse(path)
