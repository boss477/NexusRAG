import logging
import socket
import time
import uuid
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from app.config import get_settings
from app.graph.langsmith import build_sink
from app.logging_config import configure_logging
from app.ops.metrics import REGISTRY, FanoutSink, MetricsSink
from app.ops.reliability import (
    NexusError,
    RateLimitedError,
    RateLimiter,
    call_with_timeout,
    to_nexus_error,
)
from app.schemas.documents import DocumentChunk, Modality
from app.service import NexusService

settings = get_settings()
configure_logging(settings.log_level)
logger = logging.getLogger(__name__)
app = FastAPI(title=settings.app_name, version="0.1.0")
UNLIMITED_PATHS = frozenset({"/health", "/ready", "/metrics"})
limiter = RateLimiter(settings.rate_limit_per_minute, settings.rate_limit_burst) if settings.rate_limit_per_minute else None


def _route(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", None) or "unmatched"


def _error_response(error: NexusError, request: Request) -> JSONResponse:
    REGISTRY.errors.inc(code=error.code)
    headers = {}
    if isinstance(error, RateLimitedError):
        headers["Retry-After"] = str(max(1, round(error.retry_after + 0.5)))
    return JSONResponse(error.payload(getattr(request.state, "request_id", None)), error.status, headers=headers)


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id
        started = time.perf_counter()
        REGISTRY.in_flight.inc()
        try:
            if limiter is not None and request.url.path not in UNLIMITED_PATHS:
                try:
                    limiter.check(request.client.host if request.client else "unknown")
                except RateLimitedError as exc:
                    REGISTRY.rate_limited.inc(route=request.url.path)
                    response = _error_response(exc, request)
                else:
                    response = await call_next(request)
            else:
                response = await call_next(request)
        except Exception:
            REGISTRY.requests.inc(route=_route(request), method=request.method, status="500")
            raise
        finally:
            REGISTRY.in_flight.dec()
        route = _route(request)
        REGISTRY.requests.inc(route=route, method=request.method, status=str(response.status_code))
        REGISTRY.request_seconds.observe(time.perf_counter() - started, route=route, method=request.method)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s -> %s",
            request.method,
            request.url.path,
            response.status_code,
            extra={"request_id": request_id},
        )
        return response


app.add_middleware(RequestContextMiddleware)


@app.exception_handler(NexusError)
async def nexus_error_handler(request: Request, exc: NexusError) -> JSONResponse:
    return _error_response(exc, request)


@app.exception_handler(Exception)
async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("unhandled error", extra={"request_id": getattr(request.state, "request_id", None)})
    return _error_response(to_nexus_error(exc), request)


@app.get("/", tags=["system"])
async def root() -> dict[str, str]:
    return {"name": settings.app_name, "status": "running"}


@app.get("/health", tags=["system"])
async def health() -> dict[str, str]:
    return {"status": "ok", "environment": settings.environment}


@app.get("/ready", tags=["system"])
async def readiness() -> dict[str, object]:
    """Report whether required infrastructure endpoints are configured and resolvable."""
    checks = {
        "qdrant": _host_is_resolvable(settings.qdrant_url),
        "redis": _host_is_resolvable(settings.redis_url),
    }
    ready = all(checks.values())
    return {"status": "ready" if ready else "not_ready", "checks": checks}


@app.get("/metrics", tags=["system"], response_class=PlainTextResponse)
async def metrics() -> PlainTextResponse:
    if not settings.metrics_enabled:
        raise NexusError("not_found", "metrics are turned off", 404)
    return PlainTextResponse(REGISTRY.registry.render(), media_type="text/plain; version=0.0.4")


def _host_is_resolvable(url: str) -> bool:
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    try:
        socket.gethostbyname(host)
    except socket.gaierror:
        return False
    return True


@lru_cache
def get_service() -> NexusService:
    """The in-process service behind the question API: BM25 and the offline graph by default."""
    return NexusService(sink=FanoutSink(MetricsSink(REGISTRY), build_sink(settings)),
                        max_retries=settings.graph_max_retries)


class DocumentIn(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    source: str = Field(default="api", min_length=1, max_length=500)


class QuestionIn(BaseModel):
    question: str = Field(min_length=1, max_length=4_000)


api = APIRouter(prefix=settings.api_prefix, tags=["rag"])
ServiceDep = Annotated[NexusService, Depends(get_service)]


@api.post("/documents", status_code=201)
def add_document(body: DocumentIn, service: ServiceDep) -> dict[str, object]:
    chunk = DocumentChunk(document_id=uuid.uuid5(uuid.NAMESPACE_URL, body.source), text=body.text,
                          source=body.source, modality=Modality.TEXT, ordinal=0)
    service.index([chunk])
    return {"chunk_id": str(chunk.chunk_id), "source": body.source}


@api.post("/ask")
def ask(body: QuestionIn, service: ServiceDep) -> dict[str, object]:
    if not body.question.strip():
        raise NexusError("invalid_request", "question must not be blank", 400)
    answer = call_with_timeout(service.ask, settings.request_timeout_seconds, body.question, what="answering")
    return answer.as_dict()


app.include_router(api)
