"""Tiny client for any OpenAI-compatible /chat/completions endpoint (OpenAI, Groq, vLLM, Ollama ...).

One CaseLLM object exists per case and counts EVERY request, including retries, against the 10-call limit."""
import asyncio
import json
import re

import httpx

from .config import Config


class LLMBudgetExceeded(Exception):
    pass


class LLMError(Exception):
    pass


class CaseLLM:
    def __init__(self, cfg: Config, http: httpx.AsyncClient):
        self.cfg, self.http, self.calls = cfg, http, 0

    @property
    def remaining(self) -> int:
        return self.cfg.max_llm_calls - self.calls

    async def chat(self, messages: list[dict]) -> str:
        last_error, attempts, waits = None, 0, 0
        while attempts < 2:                                   # one retry on a transport/server error
            if self.remaining <= 0:
                raise LLMBudgetExceeded(f"limit of {self.cfg.max_llm_calls} LLM calls reached")
            self.calls += 1
            try:
                resp = await self.http.post(
                    f"{self.cfg.llm_base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {self.cfg.llm_api_key}"},
                    json={"model": self.cfg.llm_model, "messages": messages, "temperature": 0},
                    timeout=self.cfg.llm_timeout_s)
                if resp.status_code in (429, 503) and waits < 6:
                    # "too many requests" (free tiers): the request was refused before the model ran, so it is not
                    # a model call. Wait as the server asks, then try again.
                    self.calls -= 1
                    waits += 1
                    try:
                        delay = float(resp.headers.get("retry-after", 4 * waits))
                    except ValueError:
                        delay = 4 * waits
                    await asyncio.sleep(min(delay, 30))
                    continue
                if resp.status_code == 400:
                    recovered = recover_native_tool_call(resp)      # e.g. Groq's "tool_use_failed" for gpt-oss models
                    if recovered:
                        return recovered
                resp.raise_for_status()
                return strip_thinking(resp.json()["choices"][0]["message"]["content"] or "")
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
                last_error = exc
                if isinstance(exc, httpx.HTTPStatusError):
                    last_error = f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
                attempts += 1
        raise LLMError(f"LLM request failed: {last_error}")


def as_protocol(obj):
    """Some models call a tool in their own built-in style: {"name": "kb_search", "arguments": {...}}.
    Turn that into this project's shape {"tool_calls": [{"tool": ..., "args": ...}]}; leave everything else unchanged."""
    if not isinstance(obj, dict) or "tool_calls" in obj or "final" in obj:
        return obj
    name = obj.get("name") or obj.get("tool")
    args = obj.get("arguments", obj.get("args", obj.get("parameters")))
    if isinstance(name, str) and args is not None:
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        return {"tool_calls": [{"tool": name, "args": args if isinstance(args, dict) else {}}]}
    return obj


def recover_native_tool_call(resp) -> str | None:
    """Some servers refuse a reply with HTTP 400 'tool_use_failed' because the model used its native tool-call format,
    but they include the model's text in 'failed_generation'. Convert it to our JSON shape instead of failing."""
    try:
        error = resp.json().get("error", {})
    except ValueError:
        return None
    if error.get("code") != "tool_use_failed" or not error.get("failed_generation"):
        return None
    text = strip_thinking(str(error["failed_generation"]))
    match = re.search(r"<function=([\w.-]+)>\s*(\{.*?\})\s*</function>", text, flags=re.S)      # <function=name>{...}</function> style
    if match:
        return json.dumps(as_protocol({"name": match.group(1), "arguments": match.group(2)}))
    obj = as_protocol(extract_json(text))
    return json.dumps(obj) if isinstance(obj, dict) else None


def strip_thinking(text: str) -> str:
    """Some models print <think>...</think> before the answer."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def extract_json(text: str):
    """First complete JSON object in the text (handles ```json fences and chatter around it), else None."""
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                esc = (ch == "\\" and not esc)
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None
