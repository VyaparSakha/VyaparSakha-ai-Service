"""
app/observability/telemetry.py
==============================
Lightweight, fault-tolerant OpenTelemetry initialization for VyaparSathi AI Service.

Design goals for 8 GB home-server k3s deployment:
- Telemetry is completely optional via environment variables (OTEL_ENABLED,
  OTEL_EXPORTER_OTLP_ENDPOINT, OTEL_TRACES_EXPORTER, OTEL_TRACES_SAMPLER_ARG).
- Never crashes or blocks application startup/requests if the OTLP collector
  is unreachable or not configured.
- Uses bounded BatchSpanProcessor queues and short export timeouts.
- Never records sensitive query parameters, API keys, prompts, or PII.
"""

from __future__ import annotations

import os
from typing import Any

import structlog
from opentelemetry import trace
from opentelemetry.trace import Tracer
from pymongo import monitoring

from app.observability.metrics import record_app_error, record_mongodb_op

LOGGER = structlog.get_logger("vyaparsathi.ai.telemetry")

_INITIALIZED = False
_TRACER_PROVIDER: Any = None
_MONGO_LISTENER_REGISTERED = False

_TRACKED_MONGO_COMMANDS = frozenset({
    "find",
    "insert",
    "update",
    "delete",
    "aggregate",
    "count",
    "distinct",
    "findAndModify",
})


def is_telemetry_enabled() -> bool:
    """Return True unless OTEL_ENABLED is explicitly false/0/off."""
    raw = os.getenv("OTEL_ENABLED", "true").strip().lower()
    return raw not in {"false", "0", "no", "off"}


def get_tracer(name: str = "vyaparsathi.ai") -> Tracer:
    """Return an OpenTelemetry Tracer (no-op if tracing is not initialized)."""
    return trace.get_tracer(name)


def classify_error(exc: BaseException) -> str:
    """Classify an exception into a low-cardinality error category."""
    msg = str(exc).lower()
    exc_name = type(exc).__name__.lower()

    if "429" in msg or "rate limit" in msg or "quota" in msg or "resource_exhausted" in msg:
        return "rate_limit"
    if "timeout" in msg or "timed out" in msg or isinstance(exc, TimeoutError):
        return "timeout"
    if "401" in msg or "403" in msg or "unauthorized" in msg or "api_key" in msg or "permission" in msg:
        return "auth_error"
    if "connection" in msg or "connect" in exc_name or "network" in msg or "dns" in msg:
        return "connection_error"
    if "validation" in exc_name or "valueerror" in exc_name:
        return "validation_error"
    if "500" in msg or "502" in msg or "503" in msg or "504" in msg:
        return "server_error"
    return "unknown"


class _MongoMetricsListener(monitoring.CommandListener):
    """Lightweight PyMongo CommandListener recording duration & status without query values."""

    def __init__(self) -> None:
        self._inflight: dict[int, tuple[str, str]] = {}

    def started(self, event: monitoring.CommandStartedEvent) -> None:
        if event.command_name not in _TRACKED_MONGO_COMMANDS:
            return
        collection = "unknown"
        try:
            raw_col = event.command.get(event.command_name)
            if isinstance(raw_col, str) and raw_col:
                collection = raw_col
        except Exception:
            pass
        self._inflight[event.request_id] = (event.command_name, collection)

    def succeeded(self, event: monitoring.CommandSucceededEvent) -> None:
        meta = self._inflight.pop(event.request_id, None)
        if not meta:
            return
        op, col = meta
        record_mongodb_op(op, col, "ok", event.duration_micros / 1_000_000.0)

    def failed(self, event: monitoring.CommandFailedEvent) -> None:
        meta = self._inflight.pop(event.request_id, None)
        if not meta:
            return
        op, col = meta
        record_mongodb_op(op, col, "error", event.duration_micros / 1_000_000.0)
        record_app_error("mongodb", "command_failed")


def _parse_resource_attributes() -> dict[str, str]:
    attrs: dict[str, str] = {
        "service.name": os.getenv("OTEL_SERVICE_NAME", "vyaparsathi-ai-service"),
    }
    raw = os.getenv("OTEL_RESOURCE_ATTRIBUTES", "")
    for item in raw.split(","):
        item = item.strip()
        if "=" in item:
            k, v = item.split("=", 1)
            k, v = k.strip(), v.strip()
            if k and v:
                attrs[k] = v
    return attrs


def _build_sampler():
    from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

    raw_ratio = os.getenv("OTEL_TRACES_SAMPLER_ARG", "0.2").strip()
    try:
        ratio = max(0.0, min(1.0, float(raw_ratio)))
    except ValueError:
        ratio = 0.2
    return ParentBased(TraceIdRatioBased(ratio))


def init_telemetry(app: Any = None) -> bool:
    """
    Initialize OpenTelemetry tracing and auto-instrumentation.

    Returns True if tracing SDK was configured, False if disabled or failed.
    Safe to call multiple times; FastAPI app instrumentation runs on each passed app.
    """
    global _INITIALIZED, _TRACER_PROVIDER, _MONGO_LISTENER_REGISTERED

    if not _MONGO_LISTENER_REGISTERED:
        try:
            monitoring.register(_MongoMetricsListener())
            _MONGO_LISTENER_REGISTERED = True
        except Exception as exc:
            LOGGER.warning("mongo_metrics_listener_failed", error=str(exc)[:150])

    if not is_telemetry_enabled():
        LOGGER.info("otel_disabled_by_env")
        return False

    if not _INITIALIZED:
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            resource = Resource.create(_parse_resource_attributes())
            provider = TracerProvider(resource=resource, sampler=_build_sampler())

            traces_exporter = os.getenv("OTEL_TRACES_EXPORTER", "otlp").strip().lower()
            otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()

            if traces_exporter != "none" and otlp_endpoint:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                    OTLPSpanExporter,
                )

                endpoint = otlp_endpoint.rstrip("/")
                if not endpoint.endswith("/v1/traces"):
                    endpoint = f"{endpoint}/v1/traces"

                exporter = OTLPSpanExporter(endpoint=endpoint, timeout=5)
                processor = BatchSpanProcessor(
                    exporter,
                    max_queue_size=1024,
                    max_export_batch_size=256,
                    schedule_delay_millis=5000,
                    export_timeout_millis=5000,
                )
                provider.add_span_processor(processor)
                LOGGER.info("otel_otlp_exporter_configured", endpoint=endpoint)
            else:
                LOGGER.info("otel_tracing_local_only", reason="no_otlp_endpoint_or_exporter_none")

            trace.set_tracer_provider(provider)
            _TRACER_PROVIDER = provider
            _INITIALIZED = True

            # Instrument PyMongo (without capturing query statement values)
            try:
                from opentelemetry.instrumentation.pymongo import PymongoInstrumentor

                PymongoInstrumentor().instrument(capture_statement=False)
            except Exception as exc:
                LOGGER.warning("otel_pymongo_instrument_skipped", error=str(exc)[:150])

            # Instrument outbound HTTPX calls for trace context propagation
            try:
                from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

                HTTPXClientInstrumentor().instrument()
            except Exception as exc:
                LOGGER.warning("otel_httpx_instrument_skipped", error=str(exc)[:150])

        except Exception as exc:
            LOGGER.warning("otel_init_failed", error=str(exc)[:200])
            return False

    if app is not None:
        try:
            from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor

            FastAPIInstrumentor.instrument_app(
                app,
                excluded_urls="/health,^/$,/metrics",
            )
        except Exception as exc:
            LOGGER.warning("otel_fastapi_instrument_skipped", error=str(exc)[:150])

    return True


def shutdown_telemetry() -> None:
    """Flush and shut down the TracerProvider cleanly on app exit."""
    global _TRACER_PROVIDER, _INITIALIZED
    if _TRACER_PROVIDER is not None:
        try:
            _TRACER_PROVIDER.shutdown()
        except Exception as exc:
            LOGGER.warning("otel_shutdown_error", error=str(exc)[:150])
        finally:
            _TRACER_PROVIDER = None
            _INITIALIZED = False
