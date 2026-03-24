"""
FastAPI application entry point.
Routes:
  POST /run          - single URL scrape
  POST /run/batch    - batch scrape (concurrent)
  GET  /health       - liveness check
"""
import asyncio
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.agent import run_agent
from app.browser import BrowserManager
from app.config import get_settings
from app.models import BatchRunRequest, BatchRunResult, CompanyRunRequest, RunRequest, RunResult

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: warm-up browser on startup, clean up on shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    # Startup: initialise the shared browser instance.
    logger.info("Initialising browser …")
    await BrowserManager.get_instance()
    logger.info("Browser ready.")
    yield
    # Shutdown: close the browser cleanly.
    logger.info("Shutting down browser …")
    instance = await BrowserManager.get_instance()
    await instance.cleanup()
    logger.info("Browser closed.")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="AI Web Scraper",
    description="Claygent-like AI web scraper powered by GPT-4o-mini + Playwright",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS – allow all origins so the Lovable frontend (or any client) can connect.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["meta"])
async def health_check() -> dict:
    """Liveness probe."""
    return {"status": "ok", "model": "gpt-4o-mini"}


@app.post("/run", response_model=RunResult, tags=["scrape"])
async def run_single(request: RunRequest) -> RunResult:
    """
    Run the AI agent on a single URL.

    - **prompt**: Natural-language description of what to extract.
    - **url**: Target web page.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")

    try:
        agent_result = await run_agent(prompt=request.prompt, url=request.url)
        return RunResult(
            url=request.url,
            result=agent_result["result"],
            success=True,
            error=None,
            tokens_used=agent_result["tokens_used"],
        )
    except Exception as exc:
        logger.exception("Agent failed for URL %s", request.url)
        return RunResult(
            url=request.url,
            result=None,
            success=False,
            error=str(exc),
            tokens_used=0,
        )


@app.post("/run/company", response_model=RunResult, tags=["scrape"])
async def run_company(req: CompanyRunRequest) -> RunResult:
    """
    Lovable-friendly endpoint: send company + website, get back a description.

    - **company**: Company name.
    - **website**: Company website URL.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")

    prompt = (
        f"Research on the web what this company does and give me a brief description "
        f"of their activity in english. This is the company: {req.company}, "
        f"this is their website: {req.website}"
    )

    try:
        agent_result = await run_agent(prompt=prompt, url=req.website)
        return RunResult(
            url=req.website,
            result=agent_result["result"],
            success=True,
            error=None,
            tokens_used=agent_result["tokens_used"],
        )
    except Exception as exc:
        logger.exception("Company agent failed for %s", req.website)
        return RunResult(
            url=req.website,
            result=None,
            success=False,
            error=str(exc),
            tokens_used=0,
        )


@app.post("/run/batch", response_model=BatchRunResult, tags=["scrape"])
async def run_batch(request: BatchRunRequest) -> BatchRunResult:
    """
    Run the AI agent on a list of URLs concurrently.

    - **prompt**: Same prompt applied to every URL.
    - **urls**: List of target URLs (supports 5 000–10 000 rows).
    - **max_concurrent**: Maximum parallel requests (default 5).
    """
    settings = get_settings()
    if not settings.openai_api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY is not configured.")

    max_concurrent = min(
        request.max_concurrent,
        settings.max_concurrent_requests,
    )
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _process(url: str) -> RunResult:
        async with semaphore:
            try:
                agent_result = await run_agent(prompt=request.prompt, url=url)
                return RunResult(
                    url=url,
                    result=agent_result["result"],
                    success=True,
                    error=None,
                    tokens_used=agent_result["tokens_used"],
                )
            except Exception as exc:
                logger.warning("Batch agent failed for URL %s: %s", url, exc)
                return RunResult(
                    url=url,
                    result=None,
                    success=False,
                    error=str(exc),
                    tokens_used=0,
                )

    results = await asyncio.gather(*(_process(url) for url in request.urls))
    run_results = list(results)

    total_tokens = sum(r.tokens_used for r in run_results)
    successful = sum(1 for r in run_results if r.success)
    failed = len(run_results) - successful

    return BatchRunResult(
        results=run_results,
        total_tokens=total_tokens,
        successful=successful,
        failed=failed,
    )
