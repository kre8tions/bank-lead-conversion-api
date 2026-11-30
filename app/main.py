"""FastAPI application for the conversion-prediction service.

Design note (interview talking point): `create_app(model_path=...)` is a
factory so tests can boot three variants — good model, missing model,
different artifact — without env mutation. `app = create_app()` below is
what uvicorn imports.
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import schemas
from app.predictor import InputValidationError, Predictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

SERVICE_VERSION = "0.1.0"
DEFAULT_MODEL_PATH = "model/artifacts/model.pkl"
BATCH_CAP = int(os.environ.get("BATCH_CAP", "100"))


def create_app(model_path: str | Path | None = None) -> FastAPI:
    path = Path(model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    predictor: Predictor | None
    try:
        predictor = Predictor(path)
    except Exception as exc:  # noqa: BLE001 — startup must survive any model problem
        predictor = None
        logger.warning("predictor unavailable at startup (%s: %s) — /predict will 503",
                       type(exc).__name__, exc)

    app = FastAPI(
        title="Bank Lead Conversion API",
        version=SERVICE_VERSION,
        description="Serving a European bank's lead-conversion model "
        "(91% acc on 40k obs) as a tested, monitored service. "
        "Scaffold: synthetic placeholder model; real artifact via MLflow registry in Wk3.",
    )
    app.state.predictor = predictor

    @app.get("/health", response_model=schemas.HealthStatus)
    def health() -> schemas.HealthStatus:
        if predictor is None:
            return schemas.HealthStatus(status="degraded", predictor="down", model_version=None)
        return schemas.HealthStatus(status="ok", predictor="up", model_version=predictor.version)

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {"service": "bank-lead-conversion-api", "version": SERVICE_VERSION,
                "predictor": "up" if predictor else "down"}

    def _predict_error_response(exc: InputValidationError) -> JSONResponse:
        return JSONResponse(status_code=422,
                            content={"detail": "input validation error", "error": str(exc)})

    @app.post("/predict", response_model=schemas.PredictOut)
    def predict(request: schemas.PredictRequest) -> schemas.PredictOut | JSONResponse:
        if predictor is None:
            return JSONResponse(status_code=503, content={"detail": "model unavailable"})
        try:
            return schemas.PredictOut(**predictor.predict(request.lead.model_dump()))
        except InputValidationError as exc:
            logger.info("rejected row: %s", exc)
            return _predict_error_response(exc)

    @app.post("/predict/batch", response_model=schemas.BatchOut)
    def predict_batch(request: schemas.PredictBatchRequest) -> schemas.BatchOut | JSONResponse:
        if predictor is None:
            return JSONResponse(status_code=503, content={"detail": "model unavailable"})
        if len(request.rows) > BATCH_CAP:
            return JSONResponse(status_code=413,
                                content={"detail": f"batch size {len(request.rows)} exceeds cap {BATCH_CAP}"})
        try:
            return schemas.BatchOut(**predictor.predict_batch([r.model_dump() for r in request.rows]))
        except InputValidationError as exc:
            return _predict_error_response(exc)

    # Structured request logging now (Wk5: rotation + request-id).
    @app.middleware("http")
    async def log_requests(request: Request, call_next: Callable):
        response = await call_next(request)
        logger.info("path=%s status=%s", request.url.path, response.status_code)
        return response

    return app


app = create_app()
