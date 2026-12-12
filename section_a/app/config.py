"""All settings come from environment variables (see .env.example)."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Config:
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    data_db: str
    docs_dir: str
    max_llm_calls: int = 10          # hard limit per case (assignment)
    llm_timeout_s: float = 90.0
    tool_timeout_s: float = 30.0
    tool_retries: int = 1            # one retry after a failed tool call


def load_config() -> Config:
    read_dotenv(ROOT / ".env")        # real environment variables always win over .env
    env = lambda name, default: (os.environ.get(name) or "").strip() or default     # empty value = not set
    return Config(
        llm_base_url=env("LLM_BASE_URL", "http://localhost:11434/v1").rstrip("/"),
        llm_api_key=env("LLM_API_KEY", "ollama"),
        llm_model=env("LLM_MODEL", "qwen2.5:7b-instruct"),
        data_db=env("DATA_DB", str(ROOT / "data" / "saathi_mart.db")),
        docs_dir=env("DOCS_DIR", str(ROOT / "data" / "docs")),
    )


def read_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from .env without overriding variables that are already set (no extra package needed)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and not os.environ.get(key):
            os.environ[key] = value
