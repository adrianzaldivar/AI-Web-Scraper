import asyncio
import logging
from typing import Optional, Tuple
from playwright.async_api import async_playwright, Browser, BrowserContext, Page, Playwright

from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

MAX_CONTENT_LENGTH = 15000
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


class BrowserManager:
    """Singleton async browser manager backed by Playwright Chromium."""

    _instance: Optional["BrowserManager"] = None
    _lock: asyncio.Lock = asyncio.Lock()

    def __init__(self) -> None:
        self._playwright: Optional[Playwright] = None
        self._browser: Optional[Browser] = None
        self._initialized: bool = False

    # ------------------------------------------------------------------
    # Singleton access
    # ------------------------------------------------------------------

    @classmethod
    async def get_instance(cls) -> "BrowserManager":
        async with cls._lock:
            if cls._instance is None:
                instance = cls()
                await instance._init()
                cls._instance = instance
            return cls._instance

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def _init(self) -> None:
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=True,
            args=[
                "--no-sandbox",
                "--disable-dev-shm-usage",
                "--disable-gpu",
                "--disable-extensions",
                "--disable-background-networking",
            ],
        )
        self._initialized = True
        logger.info("Playwright Chromium browser launched.")

    async def cleanup(self) -> None:
        """Close the browser and stop Playwright. Call at application shutdown."""
        if self._browser:
            await self._browser.close()
            self._browser = None
        if self._playwright:
            await self._playwright.stop()
            self._playwright = None
        self._initialized = False
        BrowserManager._instance = None
        logger.info("Playwright browser cleaned up.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def get_page_content(self, url: str) -> Tuple[str, str]:
        """
        Navigate to *url* and return ``(clean_text, raw_html)``.

        The clean_text is stripped of scripts/styles/nav/footer elements
        and truncated to MAX_CONTENT_LENGTH characters to save tokens.
        Raises an exception on navigation or timeout errors.
        """
        if not self._initialized or self._browser is None:
            raise RuntimeError("Browser is not initialised.")

        context: BrowserContext = await self._browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1280, "height": 800},
        )
        page: Page = await context.new_page()
        try:
            await page.goto(url, timeout=30_000, wait_until="domcontentloaded")
            # Give JS-heavy pages a brief moment to settle.
            try:
                await page.wait_for_load_state("networkidle", timeout=5_000)
            except Exception:
                pass  # networkidle timeout is acceptable

            raw_html: str = await page.content()
        finally:
            await page.close()
            await context.close()

        clean_text = _clean_html(raw_html)
        return clean_text, raw_html

    async def scroll_and_get_content(self, url: str) -> str:
        """
        Load *url*, scroll to the bottom, then return clean text.
        Useful for infinite-scroll pages.
        """
        if not self._initialized or self._browser is None:
            raise RuntimeError("Browser is not initialised.")

        context: BrowserContext = await self._browser.new_context(
            user_agent=USER_AGENT,
            viewport={"width": 1280, "height": 800},
        )
        page: Page = await context.new_page()
        try:
            await page.goto(url, timeout=30_000, wait_until="domcontentloaded")
            try:
                await page.wait_for_load_state("networkidle", timeout=5_000)
            except Exception:
                pass

            # Scroll down incrementally to trigger lazy-loaded content.
            for _ in range(5):
                await page.evaluate("window.scrollBy(0, window.innerHeight)")
                await asyncio.sleep(0.4)

            raw_html: str = await page.content()
        finally:
            await page.close()
            await context.close()

        return _clean_html(raw_html)


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _clean_html(raw_html: str) -> str:
    """
    Parse *raw_html* with BeautifulSoup, strip noisy tags, and return
    plain text truncated to MAX_CONTENT_LENGTH characters.
    """
    soup = BeautifulSoup(raw_html, "html.parser")

    # Remove tags that add noise but no informational value.
    for tag in soup.find_all(["script", "style", "nav", "footer", "noscript", "iframe", "svg"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)

    # Collapse runs of blank lines.
    lines = [line for line in text.splitlines() if line.strip()]
    clean = "\n".join(lines)

    return clean[:MAX_CONTENT_LENGTH]
