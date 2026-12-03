"""FastAPI application factory; models are loaded once per lifespan/worker."""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from backend.config import CORS_ORIGINS, Settings
from backend.routes.api import router
from backend.services.inference import InferenceService, ServiceError
from src.inference.predict import ImageInputError, InvalidPredictionError


def create_app(settings=None, service=None):
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        app.state.service = service or InferenceService(settings)
        await run_in_threadpool(app.state.service.load)
        try:
            yield
        finally:
            app.state.service.close()

    app = FastAPI(title="EcoSort AI API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=CORS_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    app.include_router(router)

    @app.exception_handler(ImageInputError)
    async def image_error(request: Request, error: ImageInputError):
        code = {"too_large": 413, "unsupported": 415, "invalid": 400}[error.kind]
        return JSONResponse({"detail": str(error)}, status_code=code)

    @app.exception_handler(ServiceError)
    async def service_error(request: Request, error: ServiceError):
        return JSONResponse({"detail": str(error)}, status_code=error.status_code,
                            headers={"Retry-After": "1"} if error.status_code == 429 else None)

    @app.exception_handler(InvalidPredictionError)
    async def prediction_error(request: Request, error: InvalidPredictionError):
        return JSONResponse({"detail": "Model output is invalid; prediction unavailable."}, status_code=503)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception):
        return JSONResponse({"detail": "The request could not be completed."}, status_code=500)

    return app


app = create_app()
