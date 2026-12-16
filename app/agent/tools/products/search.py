from typing import List, Optional, Any
from pydantic import BaseModel, Field, model_validator
from langchain_core.tools import tool
from datetime import datetime
import time
from opentelemetry.trace import Status, StatusCode
from app.agent.service import search_products as fetch_search_products
from app.observability.metrics import record_business_op
from app.observability.telemetry import classify_error, get_tracer

class ProductSearchInput(BaseModel):
    query: str = Field(default="", description="Search query string or product name.")
    store_id: Optional[str] = Field(default=None, description="The ID of the store.")

    @model_validator(mode="before")
    @classmethod
    def normalize_fields(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "query" not in data or not data.get("query"):
                for alias in ("product_name", "name", "search", "search_query", "product", "item_name", "q", "title"):
                    if alias in data and data.get(alias):
                        data["query"] = str(data[alias])
                        break
        return data

class ProductSearchResult(BaseModel):
    product_id: str
    name: str
    category: str
    price: float

class ProductSearchOutput(BaseModel):
    results: List[ProductSearchResult]
    fetched_at: str

@tool("search_products", args_schema=ProductSearchInput)
async def search_products(query: str = "", store_id: Optional[str] = None) -> ProductSearchOutput:
    """
    Search for products in the store by name or query.
    """
    t0 = time.perf_counter()
    tracer = get_tracer("vyaparsathi.ai.business")
    with tracer.start_as_current_span("business.product_lookup") as span:
        span.set_attribute("operation.type", "product_lookup")
        try:
            items = await fetch_search_products(store_id or "", query)
            span.set_attribute("product.result_count", len(items))
            record_business_op("product_lookup", "ok", time.perf_counter() - t0)
            return ProductSearchOutput(
                results=[ProductSearchResult(**i) for i in items],
                fetched_at=datetime.utcnow().isoformat()
            )
        except Exception as exc:
            err_type = classify_error(exc)
            span.record_exception(exc)
            span.set_status(Status(StatusCode.ERROR, err_type))
            record_business_op("product_lookup", "error", time.perf_counter() - t0)
            raise
