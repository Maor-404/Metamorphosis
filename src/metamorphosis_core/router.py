"""OpenAI-compatible FastAPI router, telemetry WebSocket, and static HUD server."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any
import uuid

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import ORJSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import orjson
from pydantic import BaseModel, Field

import metamorphosis_core as morph_core

TELEMETRY_INTERVAL_SECONDS = 1.0
DEFAULT_MODEL_PARAMS_B = 30.0
DEFAULT_MODEL_LAYERS = 48
DEFAULT_MODEL_ARCH = "moe"
DEFAULT_ACTIVE_PARAMS_B = 3.0


def _dumps_json_text(payload: dict[str, Any]) -> str:
    """Serialize a dictionary to UTF-8 JSON text using orjson."""
    return orjson.dumps(payload).decode("utf-8")


def _normalize_mode(mode: str) -> str:
    """Normalize a solve mode label to kebab-case."""
    return mode.strip().lower().replace("_", "-")


def _normalize_backend(backend: str) -> str:
    """Normalize a backend name to snake_case."""
    return backend.strip().lower().replace("-", "_")


class ChatMessage(BaseModel):
    """Single OpenAI-compatible chat message."""

    role: str
    content: str | list[dict[str, Any]] = ""


class ChatCompletionRequest(BaseModel):
    """Request body for ``POST /v1/chat/completions``."""

    model: str | None = None
    messages: list[ChatMessage] = Field(default_factory=list)
    stream: bool = False
    max_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    dry_run: bool = False


class PlanRequest(BaseModel):
    """Request body for ``POST /api/plan`` accepting ModelMeta fields and mode."""

    model: dict[str, Any] | None = None
    name: str | None = None
    total_params_b: float | None = Field(default=None, ge=0.0)
    layer_count: int | None = Field(default=None, ge=0)
    attention_layer_count: int | None = Field(default=None, ge=0)
    hidden_size: int = Field(default=0, ge=0)
    arch: str = "dense"
    active_params_b: float | None = Field(default=None, ge=0.0)
    format: str = "gguf"
    estimated_bytes: int | None = Field(default=None, ge=0)
    mode: str = "balanced"
    draft_model_mb: int = Field(default=0, ge=0)
    apply: bool = False


@dataclass
class MorphRuntimeState:
    """Runtime state container stored on ``app.state.morph``."""

    model_id: str
    mode: str
    backend: str
    experimental_cuda: bool
    hw_profile: dict[str, Any]
    tier_plan: dict[str, Any]
    active_backend: str
    ui_dir: Path
    book_dir: Path
    bench_profile: dict[str, Any] | None = None
    last_measured_tokens_per_sec: float | None = None
    last_prefetch_hit_rate: float | None = None
    ring_buffer_stats: dict[str, Any] | None = None
    created_at: int = field(default_factory=lambda: int(time.time()))

    def ui_available(self) -> bool:
        """Return True when the static HUD entrypoint exists on disk."""
        return (self.ui_dir / "index.html").is_file()

    def book_available(self) -> bool:
        """Return True when the interactive book entrypoint exists on disk."""
        return (self.book_dir / "index.html").is_file()

    def experimental_cuda_info(self) -> dict[str, Any]:
        """Return current opt-in experimental CUDA status."""
        return morph_core.experimental_cuda_status(
            enabled=True if self.experimental_cuda else None
        )

    def record_load_plan_telemetry(self, load_plan: dict[str, Any] | None) -> None:
        """Capture real shard ring-buffer telemetry when present on a load plan."""
        if not isinstance(load_plan, dict):
            return
        rb_stats = load_plan.get("ring_buffer_stats")
        if not isinstance(rb_stats, dict):
            return
        self.ring_buffer_stats = dict(rb_stats)
        hit_rate = rb_stats.get("hit_rate")
        if isinstance(hit_rate, (int, float)) and not isinstance(hit_rate, bool):
            self.last_prefetch_hit_rate = float(hit_rate)

    def record_generation_metrics(
        self,
        *,
        status: str | None,
        measured_tokens_per_sec: float | None,
        load_plan: dict[str, Any] | None,
    ) -> None:
        """Record only real measured inference and ring-buffer telemetry."""
        if (
            status == "ok"
            and isinstance(measured_tokens_per_sec, (int, float))
            and not isinstance(measured_tokens_per_sec, bool)
        ):
            self.last_measured_tokens_per_sec = float(measured_tokens_per_sec)
        self.record_load_plan_telemetry(load_plan)

    def build_telemetry_payload(self) -> dict[str, Any]:
        """Build the shared telemetry snapshot used by status and WebSocket endpoints."""
        return {
            "timestamp": time.time(),
            "model_id": self.model_id,
            "active_backend": self.active_backend,
            "mode": self.mode,
            "hardware": self.hw_profile,
            "tier_plan": self.tier_plan,
            "kv_cache_quant": self.tier_plan.get("kv_cache_quant"),
            "supports_native_fp4": bool(
                self.tier_plan.get(
                    "supports_native_fp4",
                    self.hw_profile.get("supports_native_fp4", False),
                )
            ),
            "experimental_cuda": self.experimental_cuda_info(),
            "prefetch_hit_rate": self.last_prefetch_hit_rate,
            "ring_buffer_stats": self.ring_buffer_stats,
            "measured_tokens_per_sec": self.last_measured_tokens_per_sec,
            "warnings": list(self.tier_plan.get("warnings", [])),
        }


def _extract_message_text(content: str | list[dict[str, Any]]) -> str:
    """Flatten string or multi-part OpenAI message content to plain text."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _format_messages_prompt(messages: list[ChatMessage]) -> str:
    """Render OpenAI chat messages into a plain prompt string for runtime adapters."""
    if not messages:
        return ""
    lines = [f"{msg.role}: {_extract_message_text(msg.content)}" for msg in messages]
    return "\n".join(lines)


def _resolve_plan_model_meta(req: PlanRequest) -> dict[str, Any]:
    """Build a ``ModelMeta`` dictionary from a ``POST /api/plan`` request."""
    if req.model is not None:
        if not isinstance(req.model, dict):
            raise HTTPException(status_code=400, detail="'model' must be a JSON object.")
        return dict(req.model)

    if req.total_params_b is None:
        raise HTTPException(
            status_code=422,
            detail="Provide either 'model' or 'total_params_b' in the plan request.",
        )

    meta: dict[str, Any] = {
        "name": req.name or "custom-model",
        "total_params_b": req.total_params_b,
        "layer_count": req.layer_count if req.layer_count is not None else DEFAULT_MODEL_LAYERS,
        "hidden_size": req.hidden_size,
        "arch": req.arch,
        "format": req.format,
    }
    if req.attention_layer_count is not None:
        meta["attention_layer_count"] = req.attention_layer_count
    if req.active_params_b is not None:
        meta["active_params_b"] = req.active_params_b
    if req.estimated_bytes is not None:
        meta["estimated_bytes"] = req.estimated_bytes
    return meta


def _honest_unavailable_message(
    backend: str,
    text: str,
    warnings: list[str] | None = None,
) -> str:
    """Return an honest non-empty assistant message when a backend is unavailable."""
    if text:
        return text
    if warnings:
        return (
            f"{warnings[0]} No model was loaded and no tokens/sec measurement "
            f"was fabricated."
        )
    return (
        f"Backend '{backend}' is unavailable in this environment. "
        f"No model was loaded and no tokens/sec measurement was fabricated. "
        f"Install the optional dependency extra for '{backend}' to enable inference."
    )


def _format_sse_event(payload: dict[str, Any]) -> str:
    """Format a JSON payload as a Server-Sent Events data frame."""
    return f"data: {_dumps_json_text(payload)}\n\n"


def create_app(
    model_id: str = "morph-probe-model",
    mode: str = "balanced",
    backend: str = "auto",
    experimental_cuda: bool = False,
    tier_plan: dict[str, Any] | None = None,
) -> FastAPI:
    """Create and configure the Metamorphosis FastAPI router application."""
    normalized_mode = _normalize_mode(mode)
    normalized_backend = _normalize_backend(backend)

    hw_profile = morph_core.probe()
    if tier_plan is None:
        resolved_plan = morph_core.plan(
            {
                "name": model_id,
                "total_params_b": DEFAULT_MODEL_PARAMS_B,
                "layer_count": DEFAULT_MODEL_LAYERS,
                "arch": DEFAULT_MODEL_ARCH,
                "active_params_b": DEFAULT_ACTIVE_PARAMS_B,
            },
            mode=normalized_mode,
            hw=hw_profile,
        )
    else:
        resolved_plan = dict(tier_plan)
        resolved_mode = resolved_plan.get("mode")
        if isinstance(resolved_mode, str) and resolved_mode.strip():
            normalized_mode = _normalize_mode(resolved_mode)

    if normalized_backend == "auto":
        recommended = resolved_plan.get("recommended_backend")
        active_backend = (
            _normalize_backend(recommended)
            if isinstance(recommended, str) and recommended.strip()
            else "llamacpp"
        )
    else:
        active_backend = normalized_backend

    package_dir = Path(__file__).resolve().parent
    ui_dir = package_dir / "ui"
    book_dir = package_dir / "book"

    state = MorphRuntimeState(
        model_id=model_id,
        mode=normalized_mode,
        backend=normalized_backend,
        experimental_cuda=experimental_cuda,
        hw_profile=hw_profile,
        tier_plan=resolved_plan,
        active_backend=active_backend,
        ui_dir=ui_dir,
        book_dir=book_dir,
    )

    fastapi_app = FastAPI(
        title="Metamorphosis Router",
        version=getattr(morph_core, "__version__", "0.1.0"),
        default_response_class=ORJSONResponse,
    )
    fastapi_app.state.morph = state

    @fastapi_app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        """Return OpenAI-compatible model metadata for the configured model."""
        morph_state: MorphRuntimeState = fastapi_app.state.morph
        return {
            "object": "list",
            "data": [
                {
                    "id": morph_state.model_id,
                    "object": "model",
                    "created": morph_state.created_at,
                    "owned_by": "metamorphosis",
                }
            ],
        }

    @fastapi_app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
    ) -> dict[str, Any] | StreamingResponse:
        """Handle OpenAI-compatible chat completions with optional SSE streaming."""
        morph_state: MorphRuntimeState = fastapi_app.state.morph
        target_model = req.model or morph_state.model_id
        prompt = _format_messages_prompt(req.messages)

        try:
            adapter = morph_core.get_adapter(morph_state.active_backend)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        load_plan = adapter.build_load_plan(
            target_model,
            morph_state.tier_plan,
            hw=morph_state.hw_profile,
        )
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if req.stream:

            async def event_stream() -> AsyncIterator[str]:
                role_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": target_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant"},
                            "finish_reason": None,
                        }
                    ],
                }
                yield _format_sse_event(role_chunk)

                final_status = "backend_unavailable"
                final_tps: float | None = None
                final_warnings: list[str] = []
                final_load_plan: dict[str, Any] = load_plan
                emitted_finish = False
                emitted_any_text = False

                async for event in adapter.stream_generate(
                    target_model,
                    prompt,
                    morph_state.tier_plan,
                    max_tokens=req.max_tokens,
                    temperature=req.temperature,
                    dry_run=req.dry_run,
                    hw=morph_state.hw_profile,
                ):
                    delta_text = str(event.get("delta") or "")
                    if isinstance(event.get("status"), str):
                        final_status = event["status"]
                    if "measured_tokens_per_sec" in event:
                        raw_tps = event.get("measured_tokens_per_sec")
                        final_tps = (
                            float(raw_tps)
                            if isinstance(raw_tps, (int, float))
                            and not isinstance(raw_tps, bool)
                            else None
                        )
                    if isinstance(event.get("warnings"), list):
                        final_warnings = [str(item) for item in event["warnings"]]
                    if isinstance(event.get("load_plan"), dict):
                        final_load_plan = event["load_plan"]

                    if (
                        final_status == "backend_unavailable"
                        and not delta_text
                        and not emitted_any_text
                        and bool(event.get("done", False))
                    ):
                        delta_text = _honest_unavailable_message(
                            morph_state.active_backend, "", final_warnings
                        )

                    if delta_text:
                        emitted_any_text = True

                    is_done = bool(event.get("done", False))
                    if delta_text or is_done:
                        chunk: dict[str, Any] = {
                            "id": completion_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": target_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": delta_text} if delta_text else {},
                                    "finish_reason": "stop" if is_done else None,
                                }
                            ],
                        }
                        if is_done:
                            emitted_finish = True
                            morph_state.record_generation_metrics(
                                status=final_status,
                                measured_tokens_per_sec=final_tps,
                                load_plan=final_load_plan,
                            )
                            chunk["metamorphosis"] = {
                                "backend": morph_state.active_backend,
                                "status": final_status,
                                "measured_tokens_per_sec": final_tps,
                                "load_plan": final_load_plan,
                                "warnings": final_warnings,
                            }
                        yield _format_sse_event(chunk)

                if not emitted_finish:
                    morph_state.record_generation_metrics(
                        status=final_status,
                        measured_tokens_per_sec=final_tps,
                        load_plan=final_load_plan,
                    )
                    fallback_delta: dict[str, str] = {}
                    if final_status == "backend_unavailable" and not emitted_any_text:
                        fallback_delta["content"] = _honest_unavailable_message(
                            morph_state.active_backend, "", final_warnings
                        )
                    closing_chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": target_model,
                        "choices": [
                            {
                                "index": 0,
                                "delta": fallback_delta,
                                "finish_reason": "stop",
                            }
                        ],
                        "metamorphosis": {
                            "backend": morph_state.active_backend,
                            "status": final_status,
                            "measured_tokens_per_sec": final_tps,
                            "load_plan": final_load_plan,
                            "warnings": final_warnings,
                        },
                    }
                    yield _format_sse_event(closing_chunk)

                yield "data: [DONE]\n\n"

            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "X-Accel-Buffering": "no",
                },
            )

        result = await asyncio.to_thread(
            adapter.generate,
            target_model,
            prompt,
            morph_state.tier_plan,
            max_tokens=req.max_tokens,
            temperature=req.temperature,
            dry_run=req.dry_run,
            hw=morph_state.hw_profile,
        )
        effective_load_plan = result.load_plan if result.load_plan else load_plan
        measured_tps = (
            float(result.measured_tokens_per_sec)
            if result.status == "ok"
            and isinstance(result.measured_tokens_per_sec, (int, float))
            and not isinstance(result.measured_tokens_per_sec, bool)
            else None
        )
        morph_state.record_generation_metrics(
            status=result.status,
            measured_tokens_per_sec=measured_tps,
            load_plan=effective_load_plan,
        )

        content = (
            _honest_unavailable_message(result.backend, result.text, result.warnings)
            if result.status == "backend_unavailable"
            else result.text
        )
        prompt_tokens = int(result.prompt_tokens)
        completion_tokens = int(result.completion_tokens)

        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": target_model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "metamorphosis": {
                "backend": result.backend,
                "status": result.status,
                "elapsed_ms": result.elapsed_ms,
                "measured_tokens_per_sec": measured_tps,
                "load_plan": effective_load_plan,
                "warnings": list(result.warnings),
            },
        }

    @fastapi_app.get("/api/status")
    async def get_status(
        run_bench: bool = Query(default=False),
    ) -> dict[str, Any]:
        """Return live hardware, bench, tier plan, adapter, and UI/book availability."""
        morph_state: MorphRuntimeState = fastapi_app.state.morph
        if run_bench or morph_state.bench_profile is None:
            morph_state.bench_profile = await asyncio.to_thread(morph_core.bench)

        telemetry = morph_state.build_telemetry_payload()
        return {
            "model_id": telemetry["model_id"],
            "mode": telemetry["mode"],
            "active_backend": telemetry["active_backend"],
            "native_backend_available": morph_core.native_backend_available(),
            "hardware": telemetry["hardware"],
            "bench": morph_state.bench_profile,
            "tier_plan": telemetry["tier_plan"],
            "adapters": morph_core.list_adapters(),
            "experimental_cuda": telemetry["experimental_cuda"],
            "measured_tokens_per_sec": telemetry["measured_tokens_per_sec"],
            "prefetch_hit_rate": telemetry["prefetch_hit_rate"],
            "ring_buffer_stats": telemetry["ring_buffer_stats"],
            "ui_available": morph_state.ui_available(),
            "book_available": morph_state.book_available(),
            "warnings": telemetry["warnings"],
        }

    @fastapi_app.post("/api/plan")
    async def compute_plan(req: PlanRequest) -> dict[str, Any]:
        """Preview or apply a tier allocation plan for a custom ModelMeta payload."""
        morph_state: MorphRuntimeState = fastapi_app.state.morph
        model_meta = _resolve_plan_model_meta(req)
        try:
            computed = morph_core.plan(
                model_meta,
                mode=_normalize_mode(req.mode),
                draft_model_mb=req.draft_model_mb,
                hw=morph_state.hw_profile,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if req.apply:
            morph_state.tier_plan = computed
            computed_mode = computed.get("mode")
            if isinstance(computed_mode, str) and computed_mode.strip():
                morph_state.mode = _normalize_mode(computed_mode)
            if morph_state.backend == "auto":
                recommended = computed.get("recommended_backend")
                if isinstance(recommended, str) and recommended.strip():
                    morph_state.active_backend = _normalize_backend(recommended)

        return computed

    @fastapi_app.websocket("/ws/telemetry")
    async def telemetry_ws(websocket: WebSocket) -> None:
        """Stream live JSON telemetry snapshots over WebSocket."""
        await websocket.accept()
        morph_state: MorphRuntimeState = fastapi_app.state.morph
        try:
            while True:
                payload = morph_state.build_telemetry_payload()
                await websocket.send_text(_dumps_json_text(payload))
                await asyncio.sleep(TELEMETRY_INTERVAL_SECONDS)
        except (WebSocketDisconnect, RuntimeError):
            return

    if state.book_available():

        @fastapi_app.get("/book", include_in_schema=False)
        async def book_redirect() -> RedirectResponse:
            """Redirect /book to /book/ so relative book assets resolve cleanly."""
            return RedirectResponse(url="/book/", status_code=307)

        fastapi_app.mount(
            "/book",
            StaticFiles(directory=str(book_dir), html=True),
            name="book",
        )
    else:

        @fastapi_app.get("/book")
        async def book_missing() -> dict[str, str]:
            """Report missing interactive book assets honestly."""
            return {"status": "book_assets_missing"}

    if state.ui_available():
        fastapi_app.mount(
            "/",
            StaticFiles(directory=str(ui_dir), html=True),
            name="ui",
        )
    else:

        @fastapi_app.get("/")
        async def root_status() -> dict[str, Any]:
            """Serve a JSON health response when static HUD assets are absent."""
            morph_state: MorphRuntimeState = fastapi_app.state.morph
            return {
                "name": "metamorphosis",
                "status": "ui_assets_missing",
                "model_id": morph_state.model_id,
                "mode": morph_state.mode,
                "active_backend": morph_state.active_backend,
                "endpoints": {
                    "status": "/api/status",
                    "plan": "/api/plan",
                    "models": "/v1/models",
                    "chat_completions": "/v1/chat/completions",
                    "telemetry_ws": "/ws/telemetry",
                    "book": "/book",
                },
            }

    return fastapi_app


app = create_app()
