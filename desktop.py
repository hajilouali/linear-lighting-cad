import socket
import threading
import time
import urllib.request

import uvicorn
import webview

from app.main import app


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_server(url: str, timeout: float = 15.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.15)


def main() -> None:
    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    _wait_for_server(f"{base_url}/api/auth/status")

    webview.settings["ALLOW_DOWNLOADS"] = True
    window = webview.create_window(
        title="نور خطی CAD — سیستم طراحی و چیدمان لیزر",
        url=base_url,
        width=1360,
        height=860,
        min_size=(1024, 680),
        resizable=True,
        confirm_close=False,
    )

    try:
        webview.start(gui="edgechromium")
    except Exception:
        webview.start()
    finally:
        server.should_exit = True


if __name__ == "__main__":
    main()
