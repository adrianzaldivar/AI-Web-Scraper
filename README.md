# AI Web Scraper

A Claygent-like AI web scraper backend built with FastAPI, OpenAI gpt-4o-mini, and Playwright.

## Features

- AI agent with function calling that navigates real web pages
- Playwright headless Chromium for JavaScript-rendered pages
- BeautifulSoup for HTML cleaning
- Async batch processing with configurable concurrency (supports 5k–10k rows)
- CORS enabled for Lovable frontend or any browser client

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Install Playwright browsers

```bash
playwright install chromium
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env and set your OPENAI_API_KEY
```

### 4. Run the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API will be available at `http://localhost:8000`.
Interactive docs: `http://localhost:8000/docs`

## API Reference

### `GET /health`

Liveness check.

```json
{ "status": "ok", "model": "gpt-4o-mini" }
```

### `POST /run`

Scrape a single URL.

**Request body:**
```json
{
  "prompt": "Find the CEO name and email address",
  "url": "https://example.com/about"
}
```

**Response:**
```json
{
  "url": "https://example.com/about",
  "result": "CEO: Jane Doe, Email: jane@example.com",
  "success": true,
  "error": null,
  "tokens_used": 842
}
```

### `POST /run/batch`

Scrape multiple URLs concurrently with the same prompt.

**Request body:**
```json
{
  "prompt": "Find the company headquarters address",
  "urls": [
    "https://company-a.com/contact",
    "https://company-b.com/about",
    "https://company-c.com"
  ],
  "max_concurrent": 5
}
```

**Response:**
```json
{
  "results": [...],
  "total_tokens": 5230,
  "successful": 3,
  "failed": 0
}
```

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(required)* | Your OpenAI API key |
| `MAX_CONCURRENT_REQUESTS` | `10` | Global cap on concurrent agent runs |

## Architecture

```
POST /run  ──► ScraperAgent
                  │
                  ├─ navigate_to_url()  ──► BrowserManager (Playwright Chromium)
                  │                              └─ BeautifulSoup cleanup
                  ├─ extract_structured_data()  ──► OpenAI GPT-4o-mini
                  └─ scroll_and_get_more_content()  ──► BrowserManager
```

The agent runs an iterative loop (max 5 iterations) feeding tool results back to the model until it produces a final answer with no further tool calls.
