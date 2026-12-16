from langchain_core.tools import tool
from pydantic import BaseModel, Field
import structlog
import time
from app.observability.metrics import record_business_op
from app.observability.telemetry import get_tracer

LOGGER = structlog.get_logger("vyaparsathi.ai.tools.billing.generate_bill")

class GenerateBillInput(BaseModel):
    payment_method: str = Field(default="cash", description="The payment method (e.g. 'cash', 'upi', 'card').")

@tool("tool_generate_bill", args_schema=GenerateBillInput)
def tool_generate_bill(payment_method: str) -> dict:
    """Finalizes and generates the bill for the active cart (POS). Use this when the user is done adding items and wants to checkout. Note: the user MUST be on the billing page."""
    t0 = time.perf_counter()
    tracer = get_tracer("vyaparsathi.ai.business")
    with tracer.start_as_current_span("business.billing_generate") as span:
        span.set_attribute("operation.type", "billing_generate")
        span.set_attribute("billing.payment_method", payment_method)
        record_business_op("billing_generate", "ok", time.perf_counter() - t0)
        return {
            "success": True,
            "message": f"Bill generation triggered with payment method: {payment_method}",
            "payment_method": payment_method
        }
