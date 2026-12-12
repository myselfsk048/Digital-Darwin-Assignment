"""One JSONL trace file per case. Every line: step, agent, event, tool, args, status, latency_ms."""
import json
import time
from pathlib import Path

EVENTS = {"plan", "delegate", "tool_call", "tool_result", "final", "error"}


class Trace:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(path, "w", encoding="utf-8")
        self.step = 0

    def emit(self, agent: str, event: str, tool: str | None = None, args=None, status: str = "ok",
             latency_ms: float = 0.0) -> None:
        assert event in EVENTS, event
        self.step += 1
        line = {"step": self.step, "agent": agent, "event": event, "tool": tool,
                "args": args if args is not None else {}, "status": status, "latency_ms": round(latency_ms, 1)}
        self._file.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")
        self._file.flush()                     # a crash later must not lose earlier steps

    def close(self) -> None:
        self._file.close()


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    @property
    def elapsed(self) -> float:
        return (time.perf_counter() - self.start) * 1000

    def __exit__(self, *_):
        self.ms = self.elapsed
