"""FastAPI entry point for Build runs and the exported frontend."""

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.run_api import create_app


FRONTEND_OUT = Path(__file__).resolve().parent.parent / "frontend" / "out"

def create_web_app(frontend_out: Path = FRONTEND_OUT, **api_options):
    """Serve the exported interface and Build run API on one origin."""
    app = create_app(**api_options)
    def page(path: Path):
        if not path.is_file():
            raise HTTPException(404, "Frontend build is unavailable")
        return FileResponse(path)

    @app.get("/")
    def home():
        return page(frontend_out / "index.html")

    @app.get("/runs/{run_id}")
    @app.get("/runs/{run_id}/")
    def run_page(run_id: str):
        return page(frontend_out / "runs" / "index.html")

    if frontend_out.is_dir():
        app.mount("/", StaticFiles(directory=frontend_out), name="frontend-assets")
    return app


app = create_web_app()
