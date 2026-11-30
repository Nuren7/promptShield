"""FastAPI application for prompt classification."""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable

from fastapi import FastAPI, HTTPException, Request

from app.inference import InferenceEngine, OnnxInferenceEngine
from app.schemas import GuardRequest, GuardResponse, HealthResponse

logger = logging.getLogger(__name__)


def create_app(
    engine_factory: Callable[[], InferenceEngine] = OnnxInferenceEngine,
) -> FastAPI:
    """Create the API with an injectable inference-engine factory."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        engine = engine_factory()
        application.state.inference_engine = engine
        try:
            yield
        finally:
            engine.close()

    application = FastAPI(
        title="PromptShield",
        description="Local prompt-injection classification and policy routing.",
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        engine: InferenceEngine = request.app.state.inference_engine
        return HealthResponse(
            status="ok",
            backend=engine.backend,
            model=engine.model_name,
        )

    @application.post("/guard", response_model=GuardResponse)
    def guard(payload: GuardRequest, request: Request) -> GuardResponse:
        engine: InferenceEngine = request.app.state.inference_engine
        try:
            probability, latency_ms = engine.predict(payload.prompt)
        except Exception as exc:
            logger.exception("Local inference failed")
            raise HTTPException(
                status_code=503,
                detail="Local inference failed.",
            ) from exc

        if not 0.0 <= probability <= 1.0:
            raise HTTPException(
                status_code=503,
                detail="Inference engine returned an invalid probability.",
            )
        if probability < 0.30:
            action = "ALLOW"
        elif probability < payload.threshold:
            action = "FLAG"
        else:
            action = "BLOCK"

        return GuardResponse(
            is_safe=action == "ALLOW",
            action=action,
            injection_probability=probability,
            latency_ms=latency_ms,
        )

    return application


app = create_app()
