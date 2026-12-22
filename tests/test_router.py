"""Tests for the OpenAI-compatible FastAPI router and telemetry WebSocket."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient

from metamorphosis_core.router import create_app


def _make_test_app(*, backend: str = "auto", model_id: str = "test-model-30b") -> Any:
    return create_app(
        model_id=model_id,
        mode="balanced",
        backend=backend,
        experimental_cuda=False,
    )


def test_get_v1_models_openai_compatible() -> None:
    app = _make_test_app(model_id="morph-test-30b")
    with TestClient(app) as client:
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "list"
        assert isinstance(body["data"], list)
        assert len(body["data"]) == 1
        entry = body["data"][0]
        assert entry["id"] == "morph-test-30b"
        assert entry["object"] == "model"
        assert isinstance(entry["created"], int)
        assert entry["owned_by"] == "metamorphosis"


def test_chat_completions_non_streaming_honest_metadata() -> None:
    app = _make_test_app(backend="llamacpp", model_id="morph-test-30b")
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "morph-test-30b",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": False,
                "max_tokens": 32,
                "dry_run": True,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["id"].startswith("chatcmpl-")
        assert body["object"] == "chat.completion"
        assert isinstance(body["created"], int)
        assert body["model"] == "morph-test-30b"
        assert isinstance(body["choices"], list) and len(body["choices"]) == 1

        choice = body["choices"][0]
        assert choice["index"] == 0
        assert choice["message"]["role"] == "assistant"
        assert isinstance(choice["message"]["content"], str)
        assert choice["finish_reason"] == "stop"

        usage = body["usage"]
        assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]

        meta = body["metamorphosis"]
        assert meta["backend"] == "llamacpp"
        assert meta["status"] in {"backend_unavailable", "dry_run_plan"}
        assert meta["measured_tokens_per_sec"] is None
        assert isinstance(meta["load_plan"], dict)
        assert isinstance(meta["warnings"], list)
        if meta["status"] == "backend_unavailable":
            assert choice["message"]["content"].strip() != ""


def test_chat_completions_non_streaming_without_dry_run_when_unavailable() -> None:
    app = _make_test_app(backend="exllamav3", model_id="morph-test-exl3")
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "morph-test-exl3",
                "messages": [{"role": "user", "content": "Ping"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        meta = body["metamorphosis"]
        if meta["status"] != "ok":
            assert meta["measured_tokens_per_sec"] is None
            assert body["choices"][0]["message"]["content"].strip() != ""


def test_chat_completions_streaming_sse_chunks_and_done() -> None:
    app = _make_test_app(backend="llamacpp", model_id="morph-stream-30b")
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "morph-stream-30b",
                "messages": [{"role": "user", "content": "Stream check"}],
                "stream": True,
                "max_tokens": 16,
            },
        ) as resp:
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers.get("content-type", "")
            raw_lines = [line for line in resp.iter_lines() if line]

        assert raw_lines[-1] == "data: [DONE]"
        data_lines = [line for line in raw_lines if line.startswith("data: ")]
        assert len(data_lines) >= 3
        chunks = [json.loads(line[6:]) for line in data_lines[:-1]]
        assert all(chunk["object"] == "chat.completion.chunk" for chunk in chunks)
        assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        final_meta = chunks[-1]["metamorphosis"]
        assert final_meta["backend"] == "llamacpp"
        if final_meta["status"] in {"backend_unavailable", "dry_run_plan"}:
            assert final_meta["measured_tokens_per_sec"] is None


def test_get_api_status_schema_and_honesty() -> None:
    app = _make_test_app(model_id="morph-status-test")
    with TestClient(app) as client:
        resp = client.get("/api/status")
        assert resp.status_code == 200
        body = resp.json()
        for key in (
            "hardware",
            "tier_plan",
            "adapters",
            "experimental_cuda",
            "active_backend",
            "ui_available",
            "book_available",
            "model_id",
            "mode",
            "native_backend_available",
            "bench",
            "measured_tokens_per_sec",
            "prefetch_hit_rate",
        ):
            assert key in body, f"missing key {key}"

        assert isinstance(body["hardware"], dict)
        assert isinstance(body["tier_plan"], dict)
        assert isinstance(body["adapters"], list) and len(body["adapters"]) == 7
        assert isinstance(body["experimental_cuda"], dict)
        assert isinstance(body["active_backend"], str) and body["active_backend"]
        assert isinstance(body["ui_available"], bool)
        assert isinstance(body["book_available"], bool)
        assert body["measured_tokens_per_sec"] is None
        assert body["prefetch_hit_rate"] is None


def test_post_api_plan_previews_hybrid_ssm_moe_and_apply_flag() -> None:
    app = _make_test_app(model_id="morph-plan-preview")
    with TestClient(app) as client:
        initial_name = app.state.morph.tier_plan["model_name"]

        hybrid_resp = client.post(
            "/api/plan",
            json={
                "name": "hybrid-30b-ssm-moe",
                "total_params_b": 30.0,
                "layer_count": 52,
                "attention_layer_count": 6,
                "arch": "hybrid-ssm-moe",
                "active_params_b": 3.0,
                "format": "gguf",
                "mode": "balanced",
                "draft_model_mb": 0,
                "apply": False,
            },
        )
        assert hybrid_resp.status_code == 200
        hybrid_plan = hybrid_resp.json()
        assert hybrid_plan["model_name"] == "hybrid-30b-ssm-moe"
        assert hybrid_plan["total_layers"] == 52
        assert hybrid_plan["attention_layer_count"] == 6
        assert hybrid_plan["ssm_layer_count"] == 46
        assert hybrid_plan["ssm_state_bytes"] == 46 * 4 * 1024 * 1024
        assert (
            hybrid_plan["vram_layers"]
            + hybrid_plan["pinned_ram_layers"]
            + hybrid_plan["nvme_stream_layers"]
            == 52
        )
        assert app.state.morph.tier_plan["model_name"] == initial_name

        full_resp = client.post(
            "/api/plan",
            json={
                "name": "full-30b-attn",
                "total_params_b": 30.0,
                "layer_count": 52,
                "attention_layer_count": 52,
                "arch": "moe",
                "active_params_b": 3.0,
                "format": "gguf",
                "mode": "balanced",
                "apply": False,
            },
        )
        assert full_resp.status_code == 200
        full_plan = full_resp.json()
        assert hybrid_plan["kv_cache_bytes"] < full_plan["kv_cache_bytes"]

        apply_resp = client.post(
            "/api/plan",
            json={
                "name": "applied-hybrid-30b",
                "total_params_b": 30.0,
                "layer_count": 52,
                "attention_layer_count": 6,
                "arch": "hybrid-ssm-moe",
                "mode": "max-context",
                "apply": True,
            },
        )
        assert apply_resp.status_code == 200
        applied = apply_resp.json()
        assert applied["kv_cache_quant"] == "q4_0"
        assert app.state.morph.tier_plan["model_name"] == "applied-hybrid-30b"
        assert app.state.morph.mode == "max-context"

        bad_resp = client.post(
            "/api/plan",
            json={
                "name": "invalid-mode",
                "total_params_b": 7.0,
                "layer_count": 32,
                "mode": "nonexistent-mode",
            },
        )
        assert bad_resp.status_code == 400


def test_ws_telemetry_sends_initial_frame_immediately() -> None:
    app = _make_test_app(model_id="morph-ws-test")
    with TestClient(app) as client:
        with client.websocket_connect("/ws/telemetry") as ws:
            raw = ws.receive_text()
            frame = json.loads(raw)

        for key in (
            "timestamp",
            "active_backend",
            "mode",
            "hardware",
            "tier_plan",
            "kv_cache_quant",
            "supports_native_fp4",
            "experimental_cuda",
            "prefetch_hit_rate",
            "measured_tokens_per_sec",
            "warnings",
        ):
            assert key in frame, f"missing telemetry key {key}"

        assert isinstance(frame["timestamp"], (int, float))
        assert isinstance(frame["hardware"], dict)
        assert isinstance(frame["tier_plan"], dict)
        assert isinstance(frame["experimental_cuda"], dict)
        assert isinstance(frame["warnings"], list)
        assert frame["measured_tokens_per_sec"] is None
        assert frame["prefetch_hit_rate"] is None
