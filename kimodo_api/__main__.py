"""Start one worker, with optional owner-only Unix socket for SSH forwarding."""
import os
from pathlib import Path
import socket
import stat

import uvicorn

from .api import create_app


def serve_private(config, path: Path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    attrs = path.parent.stat()
    if attrs.st_uid != os.getuid() or stat.S_IMODE(attrs.st_mode) != 0o700:
        raise SystemExit("KIMODO_UDS requires a private, owner-controlled directory with mode 0700")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.bind(str(path))
        inode = path.stat().st_ino
        try:
            path.chmod(0o600)
            sock.listen()
            uvicorn.Server(config).run(sockets=[sock])
        finally:
            if path.is_socket() and path.stat().st_ino == inode:
                path.unlink()


def main():
    uds = os.getenv("KIMODO_UDS")
    host = "127.0.0.1" if uds else os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "18682"))
    if not 1 <= port <= 65535:
        raise SystemExit("PORT must be between 1 and 65535")
    try:
        app = create_app(host=host, private_uds=bool(uds))
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    config = uvicorn.Config(
        app, host=host, port=port, workers=1, proxy_headers=False,
        access_log=False, server_header=False, ws="none",
    )
    if uds:
        serve_private(config, Path(uds))
    else:
        uvicorn.Server(config).run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Uvicorn can re-raise SIGINT after shutting the worker down.
        pass
