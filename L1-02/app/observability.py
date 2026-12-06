import json
import logging
import sys
import time
from typing import Any


def configure_structured_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("ai_workbook")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)

    class JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            payload: dict[str, Any] = {
                "timestamp": self.formatTime(record, self.datefmt),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            }
            for key in (
                "request_id",
                "session_id",
                "thread_id",
                "node",
                "tool",
                "latency_ms",
                "prompt_tokens_est",
                "completion_tokens_est",
                "total_tokens_est",
                "status",
                "error",
            ):
                if hasattr(record, key):
                    payload[key] = getattr(record, key)
            return json.dumps(payload, default=str)

    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


class Timer:
    def __init__(self) -> None:
        self._start = 0.0
        self.elapsed_ms = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.elapsed_ms = round((time.perf_counter() - self._start) * 1000.0, 2)