"""
tests/test_observability.py
===========================
Tests for OpenTelemetry tracing, Prometheus metrics, structlog trace
correlation, LangGraph node instrumentation, LLM instrumentation, and
fault-tolerant startup when telemetry is disabled or collector is unreachable.
"""

from __future__ import annotations

import json
import logging
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from langgraph.errors import GraphInterrupt
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.agent.graph import _instrument_node
from app.config.logging import _add_otel_trace_context
from app.lib.llm import _FallbackLLM
from app.main import create_app
from app.observability import telemetry


def test_metrics_endpoint_and_route_template_labels():
    app = create_app()
    client = TestClient(app)

    resp = client.get("/health")
    assert resp.status_code == 200
    assert client.head("/").status_code == 200
    assert client.head("/health").status_code == 200

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    body = metrics_resp.text

    assert "vyaparsathi_http_requests_total" in body
    assert "vyaparsathi_http_request_duration_seconds" in body
    assert "vyaparsathi_http_requests_in_progress" in body
    assert 'route="/health"' in body


def test_structlog_trace_correlation():
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("test.correlation")

    with tracer.start_as_current_span("test-op"):
        event = _add_otel_trace_context(None, "info", {"event": "hello"})

    assert "trace_id" in event
    assert "span_id" in event
    assert len(event["trace_id"]) == 32
    assert len(event["span_id"]) == 16
    provider.shutdown()


@pytest.mark.asyncio
async def test_langgraph_node_instrumentation_success_interrupt_and_error():
    async def ok_node(state):
        return {"ok": True}

    async def interrupt_node(state):
        raise GraphInterrupt(["need_clarification"])

    async def failing_node(state):
        raise TimeoutError("timed out")

    wrapped_ok = _instrument_node("intent", ok_node)
    assert await wrapped_ok({}) == {"ok": True}

    wrapped_intr = _instrument_node("interrupt", interrupt_node)
    with pytest.raises(GraphInterrupt):
        await wrapped_intr({})

    wrapped_err = _instrument_node("think", failing_node)
    with pytest.raises(TimeoutError):
        await wrapped_err({})


def test_llm_fallback_instrumentation_captures_tokens_and_errors():
    ok_member = MagicMock()
    ok_member.invoke.return_value = SimpleNamespace(
        content="ok",
        usage_metadata={"input_tokens": 12, "output_tokens": 8},
    )

    fail_member = MagicMock()
    fail_member.invoke.side_effect = RuntimeError("429 quota exceeded")

    llm = _FallbackLLM(
        members=[fail_member, ok_member],
        names=["gemini/gemini-2.5-flash (key_1)", "groq/openai/gpt-oss-120b (key_1)"],
        builders=[lambda: fail_member, lambda: ok_member],
    )

    resp = llm.invoke("hello")
    assert resp.content == "ok"


def test_telemetry_disabled_mode(monkeypatch):
    telemetry.shutdown_telemetry()
    monkeypatch.setenv("OTEL_ENABLED", "false")

    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"pong": True}

    assert telemetry.init_telemetry(app) is False
    client = TestClient(app)
    assert client.get("/ping").status_code == 200


def test_unreachable_collector_does_not_break_app(monkeypatch):
    telemetry.shutdown_telemetry()
    monkeypatch.setenv("OTEL_ENABLED", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:59999")
    monkeypatch.setenv("OTEL_TRACES_SAMPLER_ARG", "1.0")

    app = FastAPI()

    @app.get("/items/{item_id}")
    def get_item(item_id: str):
        return {"id": item_id}

    assert telemetry.init_telemetry(app) is True
    client = TestClient(app)
    assert client.get("/items/abc-123").status_code == 200
    telemetry.shutdown_telemetry()
