"""Compatibility entry point; the Python application lives in backend/main.py."""
from backend.main import cli, configure_run_logging, run_pipeline, validate_llm_settings


if __name__ == "__main__":
    cli()
