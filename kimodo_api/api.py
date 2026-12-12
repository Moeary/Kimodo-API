"""Local or bearer-authenticated HTTP frontend."""
import asyncio
from contextlib import asynccontextmanager
from ipaddress import ip_address
import os
from pathlib import Path
from secrets import compare_digest
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response

from . import MODEL
from .auth import read_token
from .engine import Engine
from .jobs import Busy, JobQueue, TERMINAL
from .protocol import Format, MotionRequest

WEB = Path(__file__).resolve().parent.parent / "web" / "index.html"
MAX_BYTES = 4 * 1024 * 1024


def loopback(host):
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def check_bind(host, token):
    if not token and not loopback(host):
        raise ValueError("API_TOKEN is required when listening outside loopback")
    if token and (not token.isascii() or not token.isprintable() or any(c.isspace() for c in token)):
        raise ValueError("API_TOKEN must be printable ASCII without whitespace")


def authorize(request, token, private_uds):
    headers = request.headers
    host = headers.get("host", "")
    try:
        hostname = urlsplit("//" + host).hostname or ""
        origin = headers.get("origin")
        if origin and (origin == "null" or urlsplit(origin).netloc.lower() != host.lower()):
            return JSONResponse({"detail": "Cross-origin request denied"}, 403)
    except ValueError:
        return JSONResponse({"detail": "Invalid Host or Origin"}, 400)
    if not token:
        is_local = private_uds or (request.client is not None and loopback(request.client.host))
        if not loopback(hostname) or not is_local:
            return JSONResponse({"detail": "Only loopback clients permitted"}, 403)
    elif request.url.path != "/":
        credentials = headers.getlist("authorization")
        if len(credentials) != 1 or not compare_digest(credentials[0].encode(), b"Bearer " + token.encode()):
            return JSONResponse({"detail": "Bearer authentication required"}, 401,
                                headers={"WWW-Authenticate": "Bearer"})
    if request.method == "POST":
        if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return JSONResponse({"detail": "Expected application/json"}, 415)
        length = headers.get("content-length", "")
        if not length.isascii() or not length.isdecimal() or "transfer-encoding" in headers:
            return JSONResponse({"detail": "Content-Length required"}, 411)
        if len(length) > 10 or int(length) > MAX_BYTES:
            return JSONResponse({"detail": "Request exceeds 4 MiB"}, 413)


def output(view, artifact, fmt):
    if view["status"] != "done":
        raise HTTPException(409, view["error"] or "Result not ready")
    if fmt == "json":
        return JSONResponse({
            "model": MODEL, "seed": view["seed"], "fps": view["fps"], "frames": view["frames"],
            "elapsed_seconds": view["elapsed_seconds"], "joints": artifact.joints,
            "parents": artifact.parents,
        })
    return Response(
        content=artifact.bvh if fmt == "bvh" else artifact.npz,
        media_type="text/plain" if fmt == "bvh" else "application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="kimodo-motion.{fmt}"'},
    )


def create_app(engine=None, *, token=None, host=None, private_uds=False):
    token = read_token() if token is None else token
    check_bind(host or os.getenv("HOST", "127.0.0.1"), token)
    engine = engine or Engine()
    jobs = JobQueue(engine)

    @asynccontextmanager
    async def lifespan(_app):
        await asyncio.to_thread(jobs.start)
        try:
            yield
        finally:
            await asyncio.to_thread(jobs.stop)

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(request: Request, call_next):
        response = authorize(request, token, private_uds)
        if response is None:
            response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, exc):
        # Never echo prompt, headers, tokens, large arrays or non-finite values.
        issue = exc.errors()[0]
        field = ".".join(map(str, issue.get("loc", ())[:5]))
        return JSONResponse({"detail": f"{field}: {issue['msg']}"}, 422)

    @app.get("/")
    def index():
        return FileResponse(WEB, media_type="text/html")

    @app.get("/health")
    @app.get("/v1/info")
    def info():
        return {
            **engine.info(), "queue": jobs.info(), "formats": ["json", "bvh", "npz"],
            "constraints": ["fullbody"], "motion_correction": True,
        }

    def enqueue(body, on_finish=None):
        try:
            return jobs.submit(body, on_finish=on_finish)
        except Busy:
            raise HTTPException(429, "Generation queue full", headers={"Retry-After": "2"}) from None

    @app.post("/v1/generate", status_code=202)
    def submit(body: MotionRequest):
        return enqueue(body)

    def lookup(job_id):
        try:
            return jobs.lookup(job_id)
        except KeyError:
            raise HTTPException(404, "Unknown or expired job") from None

    @app.get("/v1/jobs/{job_id}")
    def status(job_id: str):
        return lookup(job_id)[0]

    @app.get("/v1/jobs/{job_id}/result")
    def result(job_id: str, format: Format = "json"):
        return output(*lookup(job_id), format)

    @app.delete("/v1/jobs/{job_id}")
    def delete(job_id: str):
        try:
            view = jobs.delete(job_id)
        except KeyError:
            raise HTTPException(404, "Unknown or expired job") from None
        return Response(status_code=204) if view is None else JSONResponse(view, 202)

    @app.post("/generate")
    async def legacy(body: MotionRequest, request: Request, format: Format = "json"):
        loop, finished = asyncio.get_running_loop(), asyncio.Event()
        key = enqueue(body, lambda: loop.call_soon_threadsafe(finished.set))["id"]
        try:
            while True:
                view, artifact = lookup(key)
                if view["status"] in TERMINAL:
                    if view["status"] == "failed":
                        raise HTTPException(503, view["error"])
                    return await asyncio.to_thread(output, view, artifact, format)
                try:
                    await asyncio.wait_for(finished.wait(), timeout=0.5)
                except TimeoutError:
                    if await request.is_disconnected():
                        raise HTTPException(499, "Client disconnected")
        finally:
            try:
                jobs.delete(key)
            except KeyError:
                pass

    return app
