import asyncio
import os
import time

from contextlib import asynccontextmanager

import structlog

from fastapi import FastAPI, Request, Response

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    generate_latest,
)

from app.config.logging import configure_logging
from app.config.database import close_connection, get_database
from app.config.redis import init_redis, close_redis
from app.workers.ai_worker import start_python_worker, stop_python_worker
from app.config.settings import get_settings

from app.routes.index import api_router

from app.services.forecast_service import _lazy_load_artifacts

from app.agent.checkpointer import (
    get_checkpointer,
    close_checkpointer,
)
from app.observability.metrics import (
    HTTP_REQUESTS_IN_PROGRESS,
    record_app_error,
    record_http_request,
)
from app.observability.telemetry import (
    classify_error,
    init_telemetry,
    shutdown_telemetry,
)


# ---------------------------------------------------------------------------
# LangSmith Configuration
# ---------------------------------------------------------------------------

def _configure_langsmith() -> None:
    """
    Configure LangSmith environment variables.

    Environment variables are configured during application startup
    before LangChain / LangGraph components are initialized.
    """

    settings = get_settings()

    if settings.langchain_api_key:
        os.environ["LANGCHAIN_API_KEY"] = (
            settings.langchain_api_key
        )

    if settings.langchain_project:
        os.environ["LANGCHAIN_PROJECT"] = (
            settings.langchain_project
        )

    os.environ["LANGCHAIN_VERBOSE"] = str(
        settings.langchain_verbose
    ).lower()

    os.environ["LANGCHAIN_TRACING_V2"] = str(
        settings.langchain_tracing_v2
    ).lower()


# ---------------------------------------------------------------------------
# FastAPI Application Lifecycle
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(application: FastAPI):
    """
    Manage application startup and shutdown resources.

    Startup:
        1. Configure structured logging.
        2. Configure LangSmith.
        3. Initialize the MongoDB database.
        4. Load forecasting model artifacts.
        5. Initialize the LangGraph MongoDB checkpointer.

    Shutdown:
        1. Close the main MongoDB database connection.
        2. Close the LangGraph checkpointer MongoDB client.
    """

    # -----------------------------------------------------------------------
    # Startup
    # -----------------------------------------------------------------------

    configure_logging()

    logger = structlog.get_logger(
        "vyaparsathi.ai.lifecycle"
    )

    logger.info(
        "application_startup"
    )

    # Configure LangSmith before agent initialization
    _configure_langsmith()

    # -----------------------------------------------------------------------
    # Main application database
    # -----------------------------------------------------------------------

    application.state.db = get_database()

    logger.info(
        "database_initialized"
    )

    # Initialize Redis connection & BullMQ worker
    application.state.redis = await init_redis()
    application.state.bullmq_worker = await start_python_worker()

    # -----------------------------------------------------------------------
    # Forecasting model
    # -----------------------------------------------------------------------

    model, feature_columns = _lazy_load_artifacts()

    application.state.forecast_model_loaded = (
        model is not None
        and feature_columns is not None
    )

    logger.info(
        "forecast_model_initialized",
        loaded=application.state.forecast_model_loaded,
    )

# -----------------------------------------------------------------------
    # LangGraph MongoDB Checkpointer
    #
    # The v0.2.0 MongoDBSaver implements both sync and async checkpoint
    # methods on the same object, so a single instance serves both
    # graph.invoke() and graph.astream_events().
    # -----------------------------------------------------------------------

    application.state.checkpointer = get_checkpointer()

    logger.info(
        "langgraph_checkpointer_initialized"
    )

    # -----------------------------------------------------------------------
    # Semantic Tool Vector Index & Non-blocking Pre-warming
    # -----------------------------------------------------------------------

    # Fast in-memory semantic tool index (< 2ms from disk cache)
    try:
        from app.agent.tools.semantic_index import SemanticToolIndex
        SemanticToolIndex.get_instance().initialize()
    except Exception as exc:
        logger.warning("semantic_index_init_failed", error=str(exc))

    # Pre-warm LLM chains and embedding model in a background thread
    # so Uvicorn binds immediately to the listening port (e.g. port 10000 on Render)
    # without any synchronous network calls or model downloads blocking the event loop.
    def _background_warmup_sync():
        try:
            from app.lib.llm import (
                get_planner_llm,
                get_reasoning_llm,
                get_intent_llm,
                get_critic_llm,
                get_small_llm,
                get_safeguard_llm,
            )
            get_planner_llm()
            get_reasoning_llm()
            get_intent_llm()
            get_critic_llm()
            get_small_llm()
            get_safeguard_llm()

            # Load FastEmbed model lazily on first Copilot search by default to save ~250-400 MB idle RAM.
            if os.getenv("WARMUP_EMBEDDING_MODEL", "false").strip().lower() in {"true", "1", "yes"}:
                from app.agent.tools.semantic_index import SemanticToolIndex
                SemanticToolIndex.get_instance().warmup_model()

            logger.info("llm_chains_prewarmed")
        except Exception as exc:
            logger.warning("background_warmup_failed", error=str(exc))

    warmup_task = asyncio.create_task(asyncio.to_thread(_background_warmup_sync))

    # -----------------------------------------------------------------------
    # Application is ready
    # -----------------------------------------------------------------------

    logger.info(
        "application_ready"
    )

    try:

        yield

    finally:

        # -------------------------------------------------------------------
        # Shutdown
        # -------------------------------------------------------------------

        if not warmup_task.done():
            warmup_task.cancel()
            try:
                await warmup_task
            except (asyncio.CancelledError, Exception):
                pass

        logger.info(
            "application_shutdown"
        )

        # Close main application database connection
        await close_connection()

        # Close BullMQ worker & Redis connection
        await stop_python_worker()
        await close_redis()

        # Close LangGraph checkpointer MongoDB client.
        await close_checkpointer()

        # Flush and shut down OpenTelemetry tracer provider.
        shutdown_telemetry()

        logger.info(
            "application_shutdown_complete"
        )


# ---------------------------------------------------------------------------
# Application Factory
# ---------------------------------------------------------------------------

def create_app() -> FastAPI:
    """
    Create and configure the FastAPI application.
    """

    application = FastAPI(
        title="VyaparSakha AI Service",
        lifespan=lifespan,
    )

    # -----------------------------------------------------------------------
    # CORS Middleware
    # -----------------------------------------------------------------------
    from fastapi.middleware.cors import CORSMiddleware
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -----------------------------------------------------------------------
    # API Routes & OAuth 2.0 Router
    # -----------------------------------------------------------------------

    application.include_router(
        api_router
    )

    from app.mcp.oauth import oauth_router
    application.include_router(
        oauth_router
    )

    # -----------------------------------------------------------------------
    # MCP (Model Context Protocol) Server Mount & Endpoints
    # -----------------------------------------------------------------------
    from app.mcp import mcp
    from app.mcp.http_handler import handle_mcp_jsonrpc
    from mcp.server.transport_security import TransportSecuritySettings

    # Configure transport security to permit remote hosts and tunnels (like ngrok)
    mcp.settings.transport_security = TransportSecuritySettings(enable_dns_rebinding_protection=False)

    # Direct JSON-RPC POST endpoints (used by ChatGPT, Claude, and Streamable HTTP clients)
    @application.post("/mcp/sse", tags=["mcp"])
    @application.post("/mcp", tags=["mcp"])
    @application.post("/sse", tags=["mcp"])
    async def mcp_post_jsonrpc(request: Request):
        """Handle incoming MCP JSON-RPC protocol requests from ChatGPT or Web MCP clients."""
        return await handle_mcp_jsonrpc(request)

    # Mount Starlette SSE app directly under /mcp (handles GET /mcp/sse and POST /mcp/messages/)
    # Note: Do NOT pass mount_path="/mcp" to sse_app() because Starlette's mount already prefixes /mcp,
    # which would otherwise cause duplicate '/mcp/mcp/messages/' resulting in 404 on action discovery.
    application.mount("/mcp", mcp.sse_app())

    @application.get("/mcp", tags=["mcp"])
    @application.get("/mcp-info", tags=["mcp"])
    async def mcp_status():
        """Returns metadata and available read-only tools on the Vyapar Sathi MCP server."""
        tools = await mcp.list_tools()
        return {
            "status": "online",
            "server": "VyaparSathi-Assistant",
            "mode": "read-only",
            "sse_endpoint": "/mcp/sse",
            "tool_count": len(tools),
            "tools": [
                {
                    "name": t.name,
                    "description": t.description.strip().splitlines()[0] if t.description else "",
                }
                for t in tools
            ],
        }

    # -----------------------------------------------------------------------
    # Pure ASGI HTTP Logging & Metrics Middleware (compatible with SSE)
    # -----------------------------------------------------------------------
    from starlette.routing import Match

    def _resolve_route_template(scope) -> str:
        route_obj = scope.get("route")
        if route_obj is not None and getattr(route_obj, "path", None):
            return route_obj.path
        app_obj = scope.get("app")
        if app_obj is not None and hasattr(app_obj, "router"):
            for r in app_obj.router.routes:
                try:
                    match, _ = r.matches(scope)
                    if match == Match.FULL and getattr(r, "path", None):
                        return r.path
                except Exception:
                    continue
        return "unmatched"

    class ASGILoggingMiddleware:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            if scope["type"] != "http":
                return await self.app(scope, receive, send)

            path = scope.get("path", "")
            method = scope.get("method", "GET")

            # SSE streams (/mcp/sse) stay open continuously; pass directly through without buffering
            if path.startswith("/mcp"):
                return await self.app(scope, receive, send)

            route_template = _resolve_route_template(scope)
            is_noise_path = path in {"/health", "/", "/metrics"}

            start_time = time.perf_counter()
            logger = structlog.get_logger("vyaparsathi.ai.http")
            if not is_noise_path:
                logger.info("http_request_start", method=method, route=route_template)

            HTTP_REQUESTS_IN_PROGRESS.labels(method=method, route=route_template).inc()
            status_code = [200]

            async def send_wrapper(message):
                if message["type"] == "http.response.start":
                    status_code[0] = message.get("status", 200)
                await send(message)

            try:
                await self.app(scope, receive, send_wrapper)
                duration_s = time.perf_counter() - start_time
                route_after = getattr(scope.get("route"), "path", None) or route_template
                record_http_request(method, route_after, status_code[0], duration_s)
                if not is_noise_path:
                    logger.info(
                        "http_request_complete",
                        method=method,
                        route=route_after,
                        status_code=status_code[0],
                        duration_ms=round(duration_s * 1000, 2),
                    )
            except Exception as exc:
                duration_s = time.perf_counter() - start_time
                route_after = getattr(scope.get("route"), "path", None) or route_template
                record_http_request(method, route_after, 500, duration_s)
                record_app_error("http", classify_error(exc))
                logger.exception(
                    "http_request_failed",
                    method=method,
                    route=route_after,
                    duration_ms=round(duration_s * 1000, 2),
                )
                raise
            finally:
                HTTP_REQUESTS_IN_PROGRESS.labels(method=method, route=route_template).dec()

    application.add_middleware(ASGILoggingMiddleware)

    # -----------------------------------------------------------------------
    # Prometheus Metrics
    # -----------------------------------------------------------------------

    @application.get(
        "/metrics",
        tags=["monitoring"],
    )
    async def metrics() -> Response:
        """
        Prometheus metrics endpoint.
        """

        return Response(
            content=generate_latest(),
            media_type=CONTENT_TYPE_LATEST,
        )

    # Initialize OpenTelemetry tracing & auto-instrumentation (optional via env)
    init_telemetry(application)

    return application


# ---------------------------------------------------------------------------
# ASGI Application
# ---------------------------------------------------------------------------

app = create_app()


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "10000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port)

