"""FastAPI application entrypoint hosting API routes, Telegram webhook,
background HITL stale-timeout monitor, and Gradio UI mounted at `/ui`.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI
from fastapi.responses import RedirectResponse
import gradio as gr

from app.config import get_int_env, load_environment, resolve_llm_mode

load_environment()

from app.api.routes import router as api_router
from app.graph import get_runner
from app.persistence import get_storage_backend_name
from app.ui.gradio_app import build_gradio_dashboard

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

TIMEOUT_POLL_INTERVAL_SECONDS = get_int_env("TIMEOUT_POLL_INTERVAL_SECONDS", 60)


async def _stale_timeout_monitor() -> None:
    """Asynchronous background loop ensuring Human_Approval_Gate never blocks indefinitely."""
    runner = get_runner()
    while True:
        try:
            escalated = runner.check_and_escalate_stale_disputes()
            if escalated:
                logger.warning("Auto-escalated %d stale dispute(s) past HITL timeout.", escalated)
        except Exception as exc:
            logger.error("Error in stale timeout monitor: %s", exc)
        await asyncio.sleep(TIMEOUT_POLL_INTERVAL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure graph runner & shared resume handler are initialized at startup
    get_runner()
    monitor_task = asyncio.create_task(_stale_timeout_monitor())
    logger.info(
        "Dispute Engine started | storage=%s | llm_mode=%s | UI mounted at /ui",
        get_storage_backend_name(),
        resolve_llm_mode(),
    )
    try:
        yield
    finally:
        monitor_task.cancel()
        try:
            await monitor_task
        except asyncio.CancelledError:
            pass


app = FastAPI(
    title="Autonomous Payment Dispute & Chargeback Resolution Engine",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
def root_redirect() -> RedirectResponse:
    """Redirect root URL directly to the Gradio Review & Testing Console."""
    return RedirectResponse(url="/ui")


app.include_router(api_router)

# Mount Gradio Review & Audit Console directly onto the FastAPI process at /ui
gradio_demo = build_gradio_dashboard()
app = gr.mount_gradio_app(app, gradio_demo, path="/ui")
