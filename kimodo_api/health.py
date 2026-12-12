"""Container health probe. The token remains in the request header."""
from http.client import HTTPConnection
import os

from .auth import read_token


def main():
    token = read_token()
    headers = {"Authorization": "Bearer " + token} if token else {}
    http = HTTPConnection("127.0.0.1", int(os.environ.get("PORT", "18682")), timeout=5)
    try:
        http.request("GET", "/health", headers=headers)
        return 0 if http.getresponse().status == 200 else 1
    finally:
        http.close()


if __name__ == "__main__":
    raise SystemExit(main())
