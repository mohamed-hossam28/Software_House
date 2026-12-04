"""Launch the local web app and open it after HTTP readiness."""

import threading
import webbrowser
from urllib.request import urlopen
from pathlib import Path

import uvicorn

FRONTEND_OUT = Path(__file__).resolve().parent.parent / "frontend" / "out"


def open_when_ready(url: str, stopped: threading.Event, open_browser=webbrowser.open, server_started=lambda: True) -> None:
    while not stopped.wait(0.1):
        if not server_started():
            continue
        try:
            with urlopen(url, timeout=0.5) as response:
                if response.status == 200:
                    open_browser(url)
                    return
        except OSError:
            continue


def main() -> None:
    if not (FRONTEND_OUT / "index.html").is_file() or not (FRONTEND_OUT / "runs" / "index.html").is_file():
        raise SystemExit("Frontend build missing. Run 'npm ci' and 'npm run build' in frontend/ first.")
    host, port = "127.0.0.1", 8000
    url = f"http://{host}:{port}/"
    stopped = threading.Event()
    server = uvicorn.Server(uvicorn.Config("backend.server:app", host=host, port=port, log_level="info"))
    opener = threading.Thread(target=open_when_ready, args=(url, stopped, webbrowser.open, lambda: server.started), daemon=True)
    opener.start()
    try:
        server.run()
    finally:
        stopped.set()
        opener.join(timeout=1)


if __name__ == "__main__":
    main()
