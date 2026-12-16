# VyaparSathi AI Service — Observability Guide

## Overview

VyaparSathi AI Service exposes **Prometheus metrics** at `/metrics` and **OpenTelemetry (OTLP/HTTP) distributed traces** with correlated `trace_id` / `span_id` fields in `structlog` JSON logs.

- **Metrics**: Scraped internally by Prometheus (`prometheus-server.monitoring.svc.cluster.local`) on port `10000` at `/metrics`.
- **Traces**: Exported asynchronously via `BatchSpanProcessor` over OTLP/HTTP (`http/protobuf`) to an OpenTelemetry Collector (`:4318`) and Grafana Tempo.
- **Fault tolerance**: If `OTEL_EXPORTER_OTLP_ENDPOINT` is empty or the collector is unreachable, the app continues serving requests normally without crashing or blocking.

---

## Packages Installed

Added to `requirements.txt` alongside `prometheus-client==0.19.0` and `structlog==24.1.0`:

| Package | Version | Purpose |
| --- | --- | --- |
| `opentelemetry-api` | `1.46.1` | Tracing API & context propagation |
| `opentelemetry-sdk` | `1.46.1` | TracerProvider, Sampler, BatchSpanProcessor |
| `opentelemetry-exporter-otlp-proto-http` | `1.46.1` | Lightweight OTLP/HTTP trace exporter |
| `opentelemetry-instrumentation-fastapi` | `0.67b1` | FastAPI span & route-template instrumentation |
| `opentelemetry-instrumentation-pymongo` | `0.67b1` | PyMongo/Motor spans (`capture_statement=False`) |
| `opentelemetry-instrumentation-httpx` | `0.67b1` | Outbound HTTPX W3C `traceparent` propagation |

---

## Files Modified & Created

- `app/observability/__init__.py` — Public observability exports
- `app/observability/metrics.py` — Low-cardinality Prometheus counters, gauges, histograms
- `app/observability/telemetry.py` — OpenTelemetry SDK setup, sampler, PyMongo CommandListener, error classifier
- `app/config/logging.py` — Injects `trace_id` and `span_id` into `structlog` JSON logs
- `app/main.py` — Initializes/shuts down OpenTelemetry; records HTTP metrics per route template
- `app/agent/graph.py` — Wraps all LangGraph nodes (`intent`, `planner`, `interrupt`, `think`, `memory_query`, `tool`, `subgraph_router`, `observe`, `critic`, `reflection`)
- `app/lib/llm.py` — Instruments `_FallbackLLM` (`invoke`, `ainvoke`) for Gemini & fallback providers (latency, retries, tokens, error classification)
- `app/routes/store_ai_routes.py` — `business.copilot_stream` span & metric
- `app/agent/tools/products/search.py` — `business.product_lookup` span & metric
- `app/agent/tools/billing/generate_bill.py` — `business.billing_generate` span & metric
- `app/services/aggregation_service.py` — `business.inventory_products_fetch` and `business.sales_history_fetch` spans & metrics
- `app/workers/ai_worker.py` — `worker.process_ai_job` span & metric
- `k8s/deployment.yml` — Prometheus scrape annotations and `OTEL_*` environment variables
- `docs/grafana-dashboard-vyaparsathi-ai.json` — Importable Grafana dashboard
- `tests/test_observability.py` — Unit & integration tests for metrics, tracing, log correlation, and disabled/unreachable collector safety

---

## Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `OTEL_ENABLED` | `true` | Set to `false` to completely disable OpenTelemetry SDK & auto-instrumentation |
| `OTEL_SERVICE_NAME` | `vyaparsathi-ai-service` | Service name reported in `service.name` resource attribute |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | `""` | Collector base URL (e.g. `http://otel-collector.monitoring.svc.cluster.local:4318`) |
| `OTEL_EXPORTER_OTLP_PROTOCOL` | `http/protobuf` | OTLP transport protocol |
| `OTEL_TRACES_EXPORTER` | `otlp` | `otlp` or `none` |
| `OTEL_METRICS_EXPORTER` | `none` | Metrics are served via `/metrics` for Prometheus |
| `OTEL_LOGS_EXPORTER` | `none` | Logs go to stdout JSON with `trace_id`/`span_id` |
| `OTEL_TRACES_SAMPLER` | `parentbased_traceidratio` | Sampling strategy |
| `OTEL_TRACES_SAMPLER_ARG` | `0.2` | Sampling rate (`0.2` = 20% in production; `1.0` for full local debugging) |
| `OTEL_RESOURCE_ATTRIBUTES` | `deployment.environment=production` | Comma-separated resource attributes |

---

## PromQL Queries for Implemented Metrics

- **HTTP request rate (req/s)**:
  `sum(rate(vyaparsathi_http_requests_total[5m])) by (route)`
- **HTTP error rate (5xx %)**:
  `sum(rate(vyaparsathi_http_requests_total{status_code=~"5.."}[5m])) / clamp_min(sum(rate(vyaparsathi_http_requests_total[5m])), 1e-9)`
- **HTTP p95 latency by route**:
  `histogram_quantile(0.95, sum(rate(vyaparsathi_http_request_duration_seconds_bucket[5m])) by (le, route))`
- **Gemini / LLM p95 latency**:
  `histogram_quantile(0.95, sum(rate(vyaparsathi_llm_request_duration_seconds_bucket[5m])) by (le, provider, model))`
- **Gemini / LLM failure rate**:
  `sum(rate(vyaparsathi_llm_requests_total{status="error"}[5m])) by (provider, model)`
- **MongoDB p95 operation latency**:
  `histogram_quantile(0.95, sum(rate(vyaparsathi_mongodb_operation_duration_seconds_bucket[5m])) by (le, operation, collection))`
- **LangGraph node p95 duration**:
  `histogram_quantile(0.95, sum(rate(vyaparsathi_langgraph_node_duration_seconds_bucket[5m])) by (le, node))`
- **CPU & Memory**:
  `rate(process_cpu_seconds_total[5m])` and `process_resident_memory_bytes`

---

## Prometheus Scrape Configuration

`k8s/deployment.yml` already includes pod annotations:
```yaml
prometheus.io/scrape: "true"
prometheus.io/port: "10000"
prometheus.io/path: "/metrics"
```
If your Prometheus instance uses static/explicit `scrape_configs` instead of pod annotation discovery, add:
```yaml
- job_name: "vyaparsathi-ai-service"
  metrics_path: /metrics
  static_configs:
    - targets: ["vyaparsathi-ai-service.vyaparsathi.svc.cluster.local:80"]
```

---

## Deploying OpenTelemetry Collector & Grafana Tempo (Separate Infrastructure)

To enable end-to-end trace viewing in Grafana on your 8 GB home server:

1. **Deploy Grafana Tempo** in the `monitoring` namespace (single-binary mode, low memory limit `256Mi`–`512Mi`, listening on OTLP/gRPC `:4317` and HTTP `:3200`).
2. **Deploy OpenTelemetry Collector** in `monitoring` (`otel-collector.monitoring.svc.cluster.local:4318`) with a `memory_limiter` processor (`limit_mib: 128`), `batch` processor, and `otlp` exporter pointing to `tempo.monitoring.svc.cluster.local:4317`.
3. **Set `OTEL_EXPORTER_OTLP_ENDPOINT`** in `k8s/deployment.yml` to `http://otel-collector.monitoring.svc.cluster.local:4318`.
4. **Add Tempo Data Source in Grafana** (`http://tempo.monitoring.svc.cluster.local:3200`) and enable Trace-to-Logs / Exemplars if desired.

---

## Local Testing & Security

Run locally:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 10000
curl http://localhost:10000/metrics
```

**Security guarantees**:
- `/metrics` is only exposed on the internal `ClusterIP` service — never route `/metrics` through your public Cloudflare Tunnel.
- `PyMongoInstrumentor` runs with `capture_statement=False` (no query filter values or credentials).
- LLM spans record `provider`, `model`, `attempt`, and token counts only — never API keys, prompts, or responses.
- All Prometheus metric labels are strictly low-cardinality.
