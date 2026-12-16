"""
app/observability/metrics.py
============================
Low-cardinality Prometheus metrics for VyaparSathi AI Service.

All labels are strictly bounded (route templates, HTTP methods/status codes,
provider/model names, MongoDB command/collection names, LangGraph node names).
Never pass user IDs, store IDs, request IDs, raw URLs, or prompts as labels.
"""

from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

# ---------------------------------------------------------------------------
# HTTP / FastAPI Metrics
# ---------------------------------------------------------------------------

HTTP_REQUEST_COUNT = Counter(
    "vyaparsathi_http_requests_total",
    "Total HTTP requests processed by VyaparSathi AI Service",
    labelnames=("method", "route", "status_code"),
)

HTTP_REQUEST_DURATION = Histogram(
    "vyaparsathi_http_request_duration_seconds",
    "HTTP request duration in seconds",
    labelnames=("method", "route", "status_code"),
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

HTTP_REQUESTS_IN_PROGRESS = Gauge(
    "vyaparsathi_http_requests_in_progress",
    "Number of HTTP requests currently in progress",
    labelnames=("method", "route"),
)

# ---------------------------------------------------------------------------
# Application Error Metrics
# ---------------------------------------------------------------------------

APP_ERRORS_TOTAL = Counter(
    "vyaparsathi_app_errors_total",
    "Total unhandled or classified application errors",
    labelnames=("component", "error_type"),
)

# ---------------------------------------------------------------------------
# LLM / Gemini Metrics
# ---------------------------------------------------------------------------

LLM_REQUEST_DURATION = Histogram(
    "vyaparsathi_llm_request_duration_seconds",
    "LLM provider request duration in seconds",
    labelnames=("provider", "model", "status"),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0),
)

LLM_REQUESTS_TOTAL = Counter(
    "vyaparsathi_llm_requests_total",
    "Total LLM provider requests",
    labelnames=("provider", "model", "status"),
)

LLM_TOKENS_TOTAL = Counter(
    "vyaparsathi_llm_tokens_total",
    "Total LLM tokens consumed",
    labelnames=("provider", "model", "token_type"),
)

# ---------------------------------------------------------------------------
# MongoDB Metrics
# ---------------------------------------------------------------------------

MONGODB_OPERATION_DURATION = Histogram(
    "vyaparsathi_mongodb_operation_duration_seconds",
    "MongoDB command execution duration in seconds",
    labelnames=("operation", "collection", "status"),
    buckets=(0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)

# ---------------------------------------------------------------------------
# LangGraph Metrics
# ---------------------------------------------------------------------------

LANGGRAPH_NODE_DURATION = Histogram(
    "vyaparsathi_langgraph_node_duration_seconds",
    "LangGraph node execution duration in seconds",
    labelnames=("node", "status"),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)

LANGGRAPH_NODE_ERRORS = Counter(
    "vyaparsathi_langgraph_node_errors_total",
    "Total LangGraph node execution failures",
    labelnames=("node", "error_type"),
)

# ---------------------------------------------------------------------------
# Business Operation Metrics
# ---------------------------------------------------------------------------

BUSINESS_OPERATION_DURATION = Histogram(
    "vyaparsathi_business_operation_duration_seconds",
    "Duration of key business operations in seconds",
    labelnames=("operation", "status"),
    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0),
)


# ---------------------------------------------------------------------------
# Recording Helpers
# ---------------------------------------------------------------------------

def record_http_request(method: str, route: str, status_code: int, duration_s: float) -> None:
    code = str(status_code)
    HTTP_REQUEST_COUNT.labels(method=method, route=route, status_code=code).inc()
    HTTP_REQUEST_DURATION.labels(method=method, route=route, status_code=code).observe(max(0.0, duration_s))


def record_app_error(component: str, error_type: str) -> None:
    APP_ERRORS_TOTAL.labels(component=component, error_type=error_type).inc()


def record_llm_call(
    provider: str,
    model: str,
    status: str,
    duration_s: float,
    input_tokens: int = 0,
    output_tokens: int = 0,
) -> None:
    LLM_REQUESTS_TOTAL.labels(provider=provider, model=model, status=status).inc()
    LLM_REQUEST_DURATION.labels(provider=provider, model=model, status=status).observe(max(0.0, duration_s))
    if input_tokens > 0:
        LLM_TOKENS_TOTAL.labels(provider=provider, model=model, token_type="input").inc(input_tokens)
    if output_tokens > 0:
        LLM_TOKENS_TOTAL.labels(provider=provider, model=model, token_type="output").inc(output_tokens)


def record_mongodb_op(operation: str, collection: str, status: str, duration_s: float) -> None:
    MONGODB_OPERATION_DURATION.labels(
        operation=operation,
        collection=collection or "unknown",
        status=status,
    ).observe(max(0.0, duration_s))


def record_langgraph_node(
    node: str,
    status: str,
    duration_s: float,
    error_type: str | None = None,
) -> None:
    LANGGRAPH_NODE_DURATION.labels(node=node, status=status).observe(max(0.0, duration_s))
    if status == "error" and error_type:
        LANGGRAPH_NODE_ERRORS.labels(node=node, error_type=error_type).inc()


def record_business_op(operation: str, status: str, duration_s: float) -> None:
    BUSINESS_OPERATION_DURATION.labels(operation=operation, status=status).observe(max(0.0, duration_s))
