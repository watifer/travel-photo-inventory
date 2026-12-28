"""One concise console line per Gemini call, with a running session total.

Output goes to stderr with flush=True, so it shows live in the console window of the creator server
(Uruchom_Kreator.bat). Counting never raises: missing usage_metadata or grounding_metadata counts as 0.
The sink can be replaced (tests use a list). Cache hits are logged but never add to the totals.
"""
from __future__ import annotations

import sys
import threading
import time
from typing import Any, Callable

_lock = threading.Lock()
_totals = {"search_calls": 0, "search_queries": 0, "tokens": 0}


def _sink_default(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


_sink: Callable[[str], None] = _sink_default


def set_sink(sink: Callable[[str], None] | None) -> None:
    """Replace where lines go (None restores stderr). Tests use this to keep the output quiet."""
    global _sink
    _sink = sink or _sink_default


def reset_session() -> None:
    with _lock:
        for key in _totals:
            _totals[key] = 0


def session_totals() -> dict[str, int]:
    with _lock:
        return dict(_totals)


def _int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def usage_of(response: Any) -> dict[str, int]:
    """Token counts and grounding counts of one response. Anything missing is 0; never raises."""
    try:
        meta = getattr(response, "usage_metadata", None)
        prompt = _int(getattr(meta, "prompt_token_count", 0))
        thoughts = _int(getattr(meta, "thoughts_token_count", 0))
        output = _int(getattr(meta, "candidates_token_count", 0))
        total = _int(getattr(meta, "total_token_count", 0)) or (prompt + thoughts + output)
        candidates = getattr(response, "candidates", None) or []
        grounding = getattr(candidates[0], "grounding_metadata", None) if candidates else None
        queries = getattr(grounding, "web_search_queries", None) or []
        chunks = getattr(grounding, "grounding_chunks", None) or []
        return {
            "prompt": prompt, "thoughts": thoughts, "output": output, "total": total,
            "search_queries": len(queries) if isinstance(queries, (list, tuple)) else 0,
            "chunks": len(chunks) if isinstance(chunks, (list, tuple)) else 0,
        }
    except Exception:  # a fake or odd response object must never break a request
        return {"prompt": 0, "thoughts": 0, "output": 0, "total": 0, "search_queries": 0, "chunks": 0}


def record_call(label: str, model: str, seconds: float, response: Any = None, *, search: bool = False,
                failed: bool = False) -> str:
    """Count and print one API call. `search` marks a call made with Google Search enabled."""
    try:
        usage = usage_of(response) if response is not None else usage_of(None)
        with _lock:
            if search:
                _totals["search_calls"] += 1
            _totals["search_queries"] += usage["search_queries"]
            _totals["tokens"] += usage["total"]
            totals = dict(_totals)
        status = "ERROR" if failed else ""
        parts = [
            f"[AI-USAGE] {label}",
            f"{status + ' ' if status else ''}model={model or '?'}",
            f"{max(seconds, 0.0):.1f}s",
            f"search_queries={usage['search_queries']} (chunks={usage['chunks']})",
            f"tokens: in={usage['prompt']} thoughts={usage['thoughts']} out={usage['output']} total={usage['total']}",
            f"sesja: search_calls={totals['search_calls']}, search_queries={totals['search_queries']}, "
            f"tokens={totals['tokens']}",
        ]
        _sink(" | ".join(parts))
        return " | ".join(parts)
    except Exception:
        return ""


def record_cache_hit(label: str) -> str:
    """A cache answer: printed, but no API call and no change to the totals."""
    try:
        with _lock:
            totals = dict(_totals)
        line = (f"[AI-USAGE] {label} | CACHE HIT | 0.01s | search_queries=0 | tokens=0 | "
                f"sesja: search_calls={totals['search_calls']}, search_queries={totals['search_queries']}, "
                f"tokens={totals['tokens']}")
        _sink(line)
        return line
    except Exception:
        return ""


class Timer:
    """`with Timer() as t: ...` then `t.seconds`."""

    def __enter__(self) -> "Timer":
        self.start = time.monotonic()
        self.seconds = 0.0
        return self

    def __exit__(self, *_exc: object) -> None:
        self.seconds = time.monotonic() - self.start


__all__ = ["record_call", "record_cache_hit", "set_sink", "reset_session", "session_totals", "usage_of", "Timer"]
