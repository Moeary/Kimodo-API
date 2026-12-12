"""Load a bearer credential from Compose secrets or the process environment."""
import os
from pathlib import Path


def read_token():
    token = os.getenv("API_TOKEN", "")
    secret_file = os.getenv("API_TOKEN_FILE")
    if secret_file:
        if token:
            raise ValueError("Set only one of API_TOKEN_FILE and API_TOKEN")
        try:
            token = Path(secret_file).read_text(encoding="ascii").rstrip("\r\n")
        except (OSError, ValueError):
            raise ValueError("Cannot read API_TOKEN_FILE") from None
        if not token:
            raise ValueError("API_TOKEN_FILE must not be empty")
    return token
