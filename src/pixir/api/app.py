"""FastAPI inference server for PIXIR Core and optional decoupled PIXIR Search."""

from __future__ import annotations

import hmac
import os
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from pixir.api.rag_service import RAGService
from pixir.api.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    MetricsResponse,
    SearchRequest,
    SearchResponse,
    SourceItem,
    format_sse_event,
)
from pixir.inference.sampling import SamplingConfig

DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "https://chat.pixir.in",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
)


@dataclass(frozen=True)
class APIConfig:
    """Server settings (safe defaults; no secrets hardcoded)."""

    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    backend_shared_secret: str | None = None
    enable_search_endpoint: bool = False
    request_timeout_s: float = 30.0
    max_body_bytes: int = 32 * 1024


class MetricsStore:
    """Thread-safe aggregate counters (never records prompts, replies, IPs, or PII)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests_total = 0
        self.chat_requests_total = 0
        self.stream_requests_total = 0
        self.search_requests_total = 0
        self.rag_hits_total = 0
        self.errors_total = 0
        self.active_streams = 0
        self._ttft_sum = 0.0
        self._ttft_count = 0
        self._lat_sum = 0.0
        self._lat_count = 0

    def inc_request(self, kind: str) -> None:
        with self._lock:
            self.requests_total += 1
            if kind == "chat":
                self.chat_requests_total += 1
            elif kind == "stream":
                self.stream_requests_total += 1
            elif kind == "search":
                self.search_requests_total += 1

    def inc_rag_hit(self) -> None:
        with self._lock:
            self.rag_hits_total += 1

    def inc_error(self) -> None:
        with self._lock:
            self.errors_total += 1

    def enter_stream(self) -> None:
        with self._lock:
            self.active_streams += 1

    def exit_stream(self) -> None:
        with self._lock:
            self.active_streams = max(0, self.active_streams - 1)

    def record_timing(self, *, latency_ms: float, ttft_ms: float | None = None) -> None:
        with self._lock:
            self._lat_sum += max(0.0, latency_ms)
            self._lat_count += 1
            if ttft_ms is not None:
                self._ttft_sum += max(0.0, ttft_ms)
                self._ttft_count += 1

    def snapshot(self) -> MetricsResponse:
        with self._lock:
            return MetricsResponse(
                requests_total=self.requests_total,
                chat_requests_total=self.chat_requests_total,
                stream_requests_total=self.stream_requests_total,
                search_requests_total=self.search_requests_total,
                rag_hits_total=self.rag_hits_total,
                errors_total=self.errors_total,
                active_streams=self.active_streams,
                avg_ttft_ms=round(self._ttft_sum / self._ttft_count, 2) if self._ttft_count else 0.0,
                avg_latency_ms=round(self._lat_sum / self._lat_count, 2) if self._lat_count else 0.0,
            )


def _sampling_from_request(req: ChatRequest) -> SamplingConfig:
    return SamplingConfig(
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        penalize_prompt=req.penalize_prompt,
    )


def _verify_backend_secret(request: Request, expected_secret: str | None) -> None:
    if not expected_secret:
        return
    provided = request.headers.get("X-PIXIR-Backend-Secret", "")
    if not hmac.compare_digest(provided, expected_secret):
        raise HTTPException(status_code=401, detail="Unauthorized request.")


def create_app(
    *,
    engine: Any | None = None,
    rag_service: RAGService | None = None,
    cfg: APIConfig | None = None,
) -> FastAPI:
    """Build the FastAPI app (accepts injected ``engine`` / ``rag_service`` for offline tests)."""
    api_cfg = cfg if cfg is not None else APIConfig()
    metrics = MetricsStore()

    app = FastAPI(title="PIXIR API", version="0.1.0", docs_url=None, redoc_url=None)
    app.state.engine = engine
    app.state.rag_service = rag_service
    app.state.metrics = metrics
    app.state.api_cfg = api_cfg

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(api_cfg.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID", "X-PIXIR-Backend-Secret"],
    )

    @app.middleware("http")
    async def request_id_and_body_guard(request: Request, call_next):  # type: ignore[no-untyped-def]
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        request.state.request_id = req_id
        content_len = request.headers.get("content-length")
        if content_len is not None:
            try:
                if int(content_len) > api_cfg.max_body_bytes:
                    metrics.inc_error()
                    return JSONResponse(
                        status_code=413,
                        content={"error": "payload_too_large", "request_id": req_id},
                        headers={"X-Request-ID": req_id},
                    )
            except ValueError:
                pass
        response = await call_next(request)
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    @app.exception_handler(Exception)
    async def safe_exception_handler(request: Request, _exc: Exception) -> JSONResponse:
        # Never leak raw tracebacks, internal paths, or secrets to clients (Rule 9).
        metrics.inc_error()
        req_id = getattr(request.state, "request_id", uuid.uuid4().hex[:16])
        return JSONResponse(
            status_code=503,
            content={
                "error": "service_unavailable",
                "message": "Experimental free-tier inference is temporarily unavailable.",
                "request_id": req_id,
            },
            headers={"X-Request-ID": req_id},
        )

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        eng = app.state.engine
        if eng is None:
            return HealthResponse(
                status="degraded",
                ready=False,
                model_name="pixir-4180k",
                version="unavailable",
                context_length=512,
                rag_available=app.state.rag_service is not None,
            )
        info = eng.health_info()
        return HealthResponse(
            status="ok",
            ready=bool(info.get("ready", True)),
            model_name=str(info.get("model_name", "pixir-4180k")),
            repo_id=info.get("repo_id"),
            version=str(info.get("version", "unknown")),
            context_length=int(info.get("context_length", 512)),
            vocab_size=info.get("vocab_size"),
            total_params=info.get("total_params"),
            device=info.get("device"),
            dtype=info.get("dtype"),
            kv_cache_bytes=info.get("kv_cache_bytes"),
            config_hash=info.get("config_hash"),
            rag_available=app.state.rag_service is not None,
        )

    @app.get("/metrics", response_model=MetricsResponse)
    def get_metrics(request: Request) -> MetricsResponse:
        _verify_backend_secret(request, api_cfg.backend_shared_secret)
        return metrics.snapshot()

    @app.post("/search", response_model=SearchResponse)
    def search(payload: SearchRequest, request: Request) -> SearchResponse:
        _verify_backend_secret(request, api_cfg.backend_shared_secret)
        if not api_cfg.enable_search_endpoint:
            raise HTTPException(status_code=403, detail="Search debug endpoint is disabled.")
        metrics.inc_request("search")
        rag: RAGService | None = app.state.rag_service
        if rag is None:
            metrics.inc_error()
            raise HTTPException(status_code=503, detail="PIXIR Search is not configured.")
        sources = [SourceItem(**s) for s in rag.search_sources(payload.query, top_k=payload.top_k)]
        return SearchResponse(
            request_id=request.state.request_id,
            query=payload.query,
            sources=sources,
        )

    @app.post("/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest, request: Request) -> ChatResponse:
        _verify_backend_secret(request, api_cfg.backend_shared_secret)
        metrics.inc_request("chat")
        eng = app.state.engine
        if eng is None:
            metrics.inc_error()
            raise HTTPException(
                status_code=503,
                detail="Experimental free-tier inference is currently resting.",
            )

        req_id = request.state.request_id
        s_cfg = _sampling_from_request(payload)
        prompt_to_run = payload.prompt
        user_input = payload.user_input
        format_chat = payload.format_chat
        sources: list[SourceItem] = []
        used_rag = False

        rag: RAGService | None = app.state.rag_service
        if payload.web_search and rag is not None:
            query_text = f"{payload.prompt} {payload.user_input}".strip()
            built = rag.build_context(query_text)
            prompt_to_run = built.prompt
            user_input = ""
            format_chat = False  # build_context already formatted chat template
            used_rag = built.used_rag
            if used_rag:
                metrics.inc_rag_hit()
            sources = [SourceItem(**s) for s in built.sources]

        t0 = time.perf_counter()
        res = eng.generate(
            prompt_to_run,
            s_cfg,
            format_chat=format_chat,
            user_input=user_input,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = eng.last_stats.get("ttft_ms")
        metrics.record_timing(latency_ms=elapsed_ms, ttft_ms=float(ttft_ms) if ttft_ms is not None else None)

        return ChatResponse(
            request_id=req_id,
            reply=res.text,
            sources=sources,
            used_rag=used_rag,
            model_version=str(eng.health_info().get("version", "unknown")),
            prompt_tokens=int(res.prompt_token_count),
            generated_tokens=int(res.generated_token_count),
            stopped_reason=str(res.stopped_reason),
            elapsed_ms=round(elapsed_ms, 2),
            ttft_ms=float(ttft_ms) if ttft_ms is not None else None,
        )

    @app.post("/chat/stream")
    async def chat_stream(payload: ChatRequest, request: Request) -> StreamingResponse:
        _verify_backend_secret(request, api_cfg.backend_shared_secret)
        metrics.inc_request("stream")
        eng = app.state.engine
        if eng is None:
            metrics.inc_error()
            raise HTTPException(
                status_code=503,
                detail="Experimental free-tier inference is currently resting.",
            )

        req_id = request.state.request_id
        s_cfg = _sampling_from_request(payload)

        async def event_generator() -> AsyncIterator[str]:
            metrics.enter_stream()
            t0 = time.perf_counter()
            t_first: float | None = None
            token_chunks = 0
            try:
                prompt_to_run = payload.prompt
                user_input = payload.user_input
                format_chat = payload.format_chat
                sources_payload: list[dict[str, Any]] = []

                rag: RAGService | None = app.state.rag_service
                if payload.web_search and rag is not None:
                    query_text = f"{payload.prompt} {payload.user_input}".strip()
                    built = rag.build_context(query_text)
                    prompt_to_run = built.prompt
                    user_input = ""
                    format_chat = False
                    sources_payload = list(built.sources)
                    if built.used_rag:
                        metrics.inc_rag_hit()

                yield format_sse_event("sources", sources_payload)

                stream_iter = eng.stream_generate(
                    prompt_to_run,
                    s_cfg,
                    format_chat=format_chat,
                    user_input=user_input,
                )
                try:
                    for chunk in stream_iter:
                        if await request.is_disconnected():
                            break
                        if (time.perf_counter() - t0) > api_cfg.request_timeout_s:
                            metrics.inc_error()
                            yield format_sse_event(
                                "error",
                                {
                                    "code": "timeout",
                                    "message": "Generation timed out.",
                                    "request_id": req_id,
                                },
                            )
                            return
                        if t_first is None:
                            t_first = time.perf_counter()
                        token_chunks += 1
                        yield format_sse_event("token", {"text": chunk})
                finally:
                    close_fn = getattr(stream_iter, "close", None)
                    if callable(close_fn):
                        close_fn()

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else elapsed_ms
                metrics.record_timing(latency_ms=elapsed_ms, ttft_ms=ttft_ms)
                yield format_sse_event(
                    "done",
                    {
                        "request_id": req_id,
                        "chunks": token_chunks,
                        "elapsed_ms": round(elapsed_ms, 2),
                        "ttft_ms": round(ttft_ms, 2),
                    },
                )
            except Exception:
                metrics.inc_error()
                yield format_sse_event(
                    "error",
                    {
                        "code": "service_unavailable",
                        "message": "Experimental free-tier inference encountered an error.",
                        "request_id": req_id,
                    },
                )
            finally:
                metrics.exit_stream()

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
                "X-Request-ID": req_id,
            },
        )

    return app


def build_app_from_env() -> FastAPI:
    """Factory used by ``uvicorn pixir.api.app:build_app_from_env --factory``."""
    origins_raw = os.environ.get("PIXIR_CORS_ORIGINS", "")
    origins = (
        tuple(o.strip() for o in origins_raw.split(",") if o.strip())
        if origins_raw.strip()
        else DEFAULT_CORS_ORIGINS
    )
    cfg = APIConfig(
        cors_origins=origins,
        backend_shared_secret=os.environ.get("PIXIR_BACKEND_SECRET") or None,
        enable_search_endpoint=os.environ.get("PIXIR_ENABLE_SEARCH_ENDPOINT", "false").lower() == "true",
        request_timeout_s=float(os.environ.get("PIXIR_REQUEST_TIMEOUT_S", "30")),
    )
    engine = None
    model_repo = os.environ.get("PIXIR_HF_REPO_ID", "Sudhanshuu/pixir-4180k")
    model_rev = os.environ.get("PIXIR_HF_REVISION", "v0.2-instruct")
    model_dir = os.environ.get("PIXIR_MODEL_DIR", "").strip()
    if model_dir:
        from pixir.inference.engine import PIXIREngine

        engine = PIXIREngine.from_local(model_dir, device=os.environ.get("PIXIR_DEVICE", "auto"))
    elif os.environ.get("PIXIR_LOAD_FROM_HF", "false").lower() == "true":
        from pixir.inference.engine import PIXIREngine

        engine = PIXIREngine.from_hf(
            model_repo,
            revision=model_rev,
            device=os.environ.get("PIXIR_DEVICE", "auto"),
        )
    return create_app(engine=engine, cfg=cfg)
