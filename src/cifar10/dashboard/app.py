"""FastAPI routes for the dashboard."""

import base64
from collections.abc import Sequence
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from cifar10.dashboard.inference import (
    CLASSES,
    IMAGE_BYTES,
    Inspector,
    Unavailable,
    UnknownRun,
)

STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = ("127.0.0.1", "localhost")


async def _read_image(request: Request) -> bytes:
    """Read exactly one raw 32x32 RGB image, refusing to buffer anything larger."""
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > IMAGE_BYTES:
            raise HTTPException(413, f"body must be {IMAGE_BYTES} bytes")
    if len(body) != IMAGE_BYTES:
        raise HTTPException(422, f"body must be {IMAGE_BYTES} bytes, got {len(body)}")
    return bytes(body)


def create_app(
    runs_dir: str = "runs",
    data_dir: str = "data",
    device: str = "auto",
    allowed_hosts: Sequence[str] = LOCAL_HOSTS,
) -> FastAPI:
    inspector = Inspector(runs_dir, data_dir, device)
    app = FastAPI(title="CIFAR-10 inspector", docs_url=None, redoc_url=None)
    # Rejects DNS-rebinding requests from web pages to this local server.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(allowed_hosts))

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob: data:; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-cache"
        return response

    @app.exception_handler(UnknownRun)
    def unknown_run(request: Request, error: UnknownRun) -> JSONResponse:
        return JSONResponse({"detail": "unknown model"}, status_code=404)

    @app.exception_handler(Unavailable)
    def unavailable(request: Request, error: Unavailable) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/models")
    def models() -> dict:
        return {"classes": CLASSES, "models": inspector.list_models()}

    @app.get("/api/metrics")
    def metrics() -> dict:
        return inspector.metrics()

    @app.post("/api/predict")
    async def predict(request: Request, model: str) -> dict:
        pixels = await _read_image(request)
        return {
            "probabilities": await run_in_threadpool(inspector.predict, model, pixels)
        }

    @app.post("/api/occlusion")
    async def occlusion(request: Request, model: str) -> dict:
        pixels = await _read_image(request)
        return await run_in_threadpool(inspector.occlusion, model, pixels)

    @app.get("/api/test/confusion")
    def confusion(model: str) -> dict:
        return inspector.confusion(model)

    @app.get("/api/test/samples")
    def samples(
        model: str,
        true: int = Query(ge=0, le=9),
        pred: int = Query(ge=0, le=9),
        limit: int = Query(24, ge=1, le=60),
    ) -> list[dict]:
        found = inspector.samples(model, true, pred, limit)
        for item in found:
            item["pixels"] = base64.b64encode(item["pixels"]).decode("ascii")
        return found

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
