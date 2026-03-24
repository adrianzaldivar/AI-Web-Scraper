"""
Core AI agent that orchestrates browser navigation and data extraction
using OpenAI gpt-4o-mini with function (tool) calling.
"""
import json
import logging
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from app.browser import BrowserManager
from app.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL = "gpt-4o-mini"
MAX_ITERATIONS = 5

SYSTEM_PROMPT = (
    "You are a web research agent. Your job is to visit URLs and extract specific "
    "information as requested. Be concise and return only the requested data. "
    "You MUST start by calling navigate_to_url to visit the website. "
    "NEVER answer from memory or say you cannot browse — always use the tools to navigate first. "
    "When you have gathered enough information, respond with the final answer directly "
    "without calling any more tools."
)

TOOLS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "navigate_to_url",
            "description": (
                "Navigate to a URL using a real browser and return the page title "
                "and full visible text content (cleaned of scripts/styles)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The fully-qualified URL to navigate to.",
                    }
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_structured_data",
            "description": (
                "Given specific instructions, extract structured data from the current "
                "page content and return it as a JSON object."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "instructions": {
                        "type": "string",
                        "description": (
                            "Plain-language description of what data to extract, "
                            "e.g. 'Extract the CEO name and email address'."
                        ),
                    }
                },
                "required": ["instructions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "scroll_and_get_more_content",
            "description": (
                "Scroll down the current page to load lazy/infinite-scroll content "
                "and return the additional text."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class ScraperAgent:
    """
    Stateless agent: create a new instance per request.
    """

    def __init__(self, prompt: str, url: str) -> None:
        self.prompt = prompt
        self.url = url
        self.settings = get_settings()
        self.client = AsyncOpenAI(api_key=self.settings.openai_api_key)
        self._current_page_content: str = ""
        self._current_url: str = url
        self._tokens_used: int = 0
        self._steps: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self) -> Dict[str, Any]:
        """
        Run the agent loop and return:
        ``{"result": <data>, "steps": [...], "tokens_used": int}``
        """
        messages: List[ChatCompletionMessageParam] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {self.prompt}\nURL: {self.url}"},
        ]

        final_result: Any = None

        for iteration in range(MAX_ITERATIONS):
            logger.debug("Agent iteration %d/%d", iteration + 1, MAX_ITERATIONS)

            # Force navigate_to_url on the first iteration to prevent the model
            # from answering from memory instead of actually browsing the site.
            tool_choice: Any = (
                {"type": "function", "function": {"name": "navigate_to_url"}}
                if iteration == 0
                else "auto"
            )

            response = await self.client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=TOOLS,
                tool_choice=tool_choice,
            )

            usage = response.usage
            if usage:
                self._tokens_used += usage.total_tokens

            assistant_message = response.choices[0].message

            # Append the raw assistant message (convert to dict for the list).
            messages.append(assistant_message.model_dump(exclude_unset=False))  # type: ignore[arg-type]

            tool_calls = assistant_message.tool_calls

            # No tool calls → model has produced its final answer.
            if not tool_calls:
                final_result = assistant_message.content
                self._steps.append(
                    {"iteration": iteration + 1, "action": "final_answer", "content": final_result}
                )
                break

            # Execute each tool call and feed results back.
            for tool_call in tool_calls:
                fn_name = tool_call.function.name
                try:
                    fn_args: Dict[str, Any] = json.loads(tool_call.function.arguments or "{}")
                except json.JSONDecodeError:
                    fn_args = {}

                logger.debug("Calling tool: %s  args: %s", fn_name, fn_args)
                tool_result = await self._dispatch_tool(fn_name, fn_args)

                self._steps.append(
                    {
                        "iteration": iteration + 1,
                        "action": fn_name,
                        "args": fn_args,
                        "result_preview": str(tool_result)[:300],
                    }
                )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(tool_result),
                    }
                )
        else:
            # Exceeded max iterations — return whatever the last assistant message said.
            last = messages[-1]
            if isinstance(last, dict):
                final_result = last.get("content", "Max iterations reached without a final answer.")
            else:
                final_result = "Max iterations reached without a final answer."

        return {
            "result": final_result,
            "steps": self._steps,
            "tokens_used": self._tokens_used,
        }

    # ------------------------------------------------------------------
    # Tool dispatcher
    # ------------------------------------------------------------------

    async def _dispatch_tool(self, name: str, args: Dict[str, Any]) -> str:
        if name == "navigate_to_url":
            return await self._tool_navigate(args.get("url", self.url))
        if name == "extract_structured_data":
            return await self._tool_extract(args.get("instructions", ""))
        if name == "scroll_and_get_more_content":
            return await self._tool_scroll()
        return f"Unknown tool: {name}"

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    async def _tool_navigate(self, url: str) -> str:
        """Load *url* with Playwright and return page title + clean text."""
        try:
            browser = await BrowserManager.get_instance()
            clean_text, raw_html = await browser.get_page_content(url)
            self._current_page_content = clean_text
            self._current_url = url

            # Extract title from the HTML for context.
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(raw_html, "html.parser")
            title = soup.title.string.strip() if soup.title and soup.title.string else "No title"

            return f"Page Title: {title}\n\nContent:\n{clean_text}"
        except Exception as exc:
            logger.warning("navigate_to_url failed for %s: %s", url, exc)
            return f"Error navigating to {url}: {exc}"

    async def _tool_extract(self, instructions: str) -> str:
        """
        Ask GPT to extract structured data from the currently loaded page content.
        Returns a JSON string.
        """
        if not self._current_page_content:
            return json.dumps({"error": "No page content loaded. Call navigate_to_url first."})

        extraction_prompt = (
            f"From the following web page content, extract the requested information.\n\n"
            f"Instructions: {instructions}\n\n"
            f"Page Content:\n{self._current_page_content}\n\n"
            "Return a JSON object with the extracted data. "
            "If a field is not found, set its value to null."
        )

        try:
            response = await self.client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You are a data extraction assistant. Always respond with valid JSON."},
                    {"role": "user", "content": extraction_prompt},
                ],
                response_format={"type": "json_object"},
            )
            if response.usage:
                self._tokens_used += response.usage.total_tokens

            return response.choices[0].message.content or "{}"
        except Exception as exc:
            logger.warning("extract_structured_data failed: %s", exc)
            return json.dumps({"error": str(exc)})

    async def _tool_scroll(self) -> str:
        """Scroll the current page and return the refreshed content."""
        if not self._current_url:
            return "No URL loaded. Call navigate_to_url first."

        try:
            browser = await BrowserManager.get_instance()
            content = await browser.scroll_and_get_content(self._current_url)
            self._current_page_content = content
            return f"Scrolled page content:\n{content}"
        except Exception as exc:
            logger.warning("scroll_and_get_more_content failed: %s", exc)
            return f"Error scrolling page: {exc}"


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

async def run_agent(prompt: str, url: str) -> Dict[str, Any]:
    """Create a ScraperAgent and run it. Returns the standard result dict."""
    agent = ScraperAgent(prompt=prompt, url=url)
    return await agent.run()


async def get_company_description(company: str, url: str) -> Dict[str, Any]:
    """
    Fast path for company descriptions: one browser fetch + one LLM call.
    If the website fails or returns too little content, falls back to a
    DuckDuckGo web search so we always have real data to work with.
    """
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key)
    tokens = 0
    source = "website"

    browser = await BrowserManager.get_instance()

    # Step 1: try the company website
    clean_text = ""
    try:
        clean_text, _ = await browser.get_page_content(url)
    except Exception as exc:
        logger.warning("Browser fetch failed for %s: %s", url, exc)

    # Step 2: if website gave us too little, search the web instead
    if len(clean_text.strip()) < 200:
        source = "web search"
        query = quote_plus(f"{company} company what do they do")
        search_url = f"https://duckduckgo.com/?q={query}&ia=web"
        try:
            clean_text, _ = await browser.get_page_content(search_url)
            logger.info("Used DuckDuckGo fallback for %s", company)
        except Exception as exc:
            logger.warning("DuckDuckGo search failed for %s: %s", company, exc)
            clean_text = ""

    # Step 3: single LLM call
    if clean_text:
        user_msg = (
            f"Company: {company}\nWebsite: {url}\n\n"
            f"Content source: {source}\n"
            f"Content:\n{clean_text}\n\n"
            "Based on the content above, write a brief 1-2 sentence description "
            "of what this company does. Be concise and factual."
        )
    else:
        user_msg = (
            f"Company: {company}\nWebsite: {url}\n\n"
            "No web content could be retrieved. Based on the company name and URL only, "
            "write a brief 1-2 sentence description of what this company likely does."
        )

    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": "You are a concise business analyst. Respond in English only."},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=150,
        temperature=0,
    )
    tokens = response.usage.total_tokens if response.usage else 0
    result = response.choices[0].message.content or ""

    return {"result": result, "tokens_used": tokens, "steps": []}
