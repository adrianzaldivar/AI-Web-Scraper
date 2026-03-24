from pydantic import BaseModel
from typing import Any, List, Optional


class RunRequest(BaseModel):
    prompt: str  # e.g. "Find the CEO name and email"
    url: str     # e.g. "https://company.com/about"


class CompanyRunRequest(BaseModel):
    company: str   # e.g. "OpenAI"
    website: str   # e.g. "https://openai.com"


class BatchRunRequest(BaseModel):
    prompt: str          # same prompt for all rows
    urls: List[str]      # list of URLs, one per row
    max_concurrent: int = 5  # concurrent requests


class RunResult(BaseModel):
    url: str
    result: Any          # extracted data (string or dict)
    success: bool
    error: Optional[str] = None
    tokens_used: int


class BatchRunResult(BaseModel):
    results: List[RunResult]
    total_tokens: int
    successful: int
    failed: int
