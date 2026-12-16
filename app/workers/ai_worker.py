import asyncio
import time
import structlog
from bullmq import Worker
from opentelemetry.trace import Status, StatusCode
from app.config.redis import get_clean_redis_url
from app.observability.metrics import record_app_error, record_business_op
from app.observability.telemetry import classify_error, get_tracer

logger = structlog.get_logger("vyaparsathi.ai.worker")

_worker: Worker | None = None


async def process_ai_job(job, job_token: str):
    logger.info("processing_bullmq_job", job_id=job.id, job_name=job.name)
    t0 = time.perf_counter()
    tracer = get_tracer("vyaparsathi.ai.worker")
    op_name = f"worker_{job.name}"
    with tracer.start_as_current_span("worker.process_ai_job") as span:
        span.set_attribute("operation.type", "background_worker")
        span.set_attribute("worker.job_name", str(job.name))
        try:
            if job.name == "generate_forecast":
                from app.services.forecast_service import generate_forecast
                store_id = job.data.get("storeId", "default")
                timeframe = job.data.get("timeframe", "30d")
                # Execute forecasting service
                result = await generate_forecast(store_id=store_id, timeframe=timeframe)
                record_business_op(op_name, "ok", time.perf_counter() - t0)
                return {"status": "success", "result": result}

            elif job.name == "generate_excel_report":
                # Document generation job
                report_title = job.data.get("title", "Report")
                record_business_op(op_name, "ok", time.perf_counter() - t0)
                return {"status": "success", "report": report_title, "url": "generated_file.xlsx"}

            elif job.name == "ping_test":
                record_business_op(op_name, "ok", time.perf_counter() - t0)
                return {"pong": True, "message": "Python BullMQ Worker active!"}

            else:
                logger.warning("unknown_job_type", job_name=job.name)
                record_business_op(op_name, "ignored", time.perf_counter() - t0)
                return {"status": "ignored", "reason": f"Unknown job name '{job.name}'"}

        except Exception as e:
            err_type = classify_error(e)
            span.record_exception(e)
            span.set_status(Status(StatusCode.ERROR, err_type))
            record_business_op(op_name, "error", time.perf_counter() - t0)
            record_app_error("worker", err_type)
            logger.error("bullmq_job_failed", job_id=job.id, error=str(e))
            raise e


async def start_python_worker() -> Worker | None:
    global _worker
    redis_url = get_clean_redis_url()
    if not redis_url:
        logger.warning("bullmq_worker_skipped_no_redis_url")
        return None

    try:
        # Initialize Python BullMQ worker connected to 'ai-tasks' queue
        _worker = Worker("ai-tasks", process_ai_job, {"connection": redis_url})
        logger.info("python_bullmq_worker_started", queue="ai-tasks")
        return _worker
    except Exception as e:
        logger.error("python_bullmq_worker_start_failed", error=str(e))
        return None


async def stop_python_worker():
    global _worker
    if _worker:
        try:
            await _worker.close()
            logger.info("python_bullmq_worker_stopped")
        except Exception as e:
            logger.error("python_bullmq_worker_stop_failed", error=str(e))
        finally:
            _worker = None


if __name__ == "__main__":
    async def main():
        worker = await start_python_worker()
        if worker:
            print("[Python BullMQ Worker] Listening on queue 'ai-tasks'...")
            # Keep process running
            while True:
                await asyncio.sleep(1)

    try:
        asyncio.run(main())
    except (KeyboardInterrupt, SystemExit):
        print("Worker stopped.")
