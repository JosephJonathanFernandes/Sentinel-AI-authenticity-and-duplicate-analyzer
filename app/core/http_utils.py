"""Minimal JSON-over-HTTP helper used by webhooks and metadata sync.

Uses only the standard library so no extra dependency is required.  All
failures are returned as :class:`HttpResult` objects rather than raised — a
failed notification must never break a scan.

Security / privacy notes
------------------------
* Request bodies are metadata only.  Callers are responsible for ensuring no
  image bytes are ever placed in a payload.
* Localhost URLs bypass the system proxy so tests and local integrations work
  even on machines with a corporate proxy configured.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Mapping, Optional
from urllib import error, parse, request


@dataclass
class HttpResult:
    """Outcome of a JSON POST attempt."""

    success: bool
    status_code: Optional[int] = None
    attempts: int = 0
    error: Optional[str] = None
    response_body: Optional[str] = None


def _is_loopback(url: str) -> bool:
    try:
        host = parse.urlparse(url).hostname or ""
    except ValueError:
        return False
    return host in {"localhost", "127.0.0.1", "::1"}


def _build_opener(url: str):
    if _is_loopback(url):
        # Never send loopback traffic through a corporate proxy.
        return request.build_opener(request.ProxyHandler({}))
    return request.build_opener()


def _should_retry(status_code: Optional[int]) -> bool:
    if status_code is None:
        return True  # connection-level failure
    return status_code >= 500 or status_code == 429


def post_json(
    url: str,
    payload: dict | str | bytes,
    *,
    headers: Optional[Mapping[str, str]] = None,
    timeout: float = 5.0,
    max_attempts: int = 3,
    backoff_seconds: float = 0.5,
) -> HttpResult:
    """POST a JSON payload, retrying transient failures with backoff.

    Parameters
    ----------
    url : str
        Target endpoint (``http`` or ``https``).
    payload : dict | str | bytes
        Dicts are serialised with ``json.dumps``.
    headers : mapping | None
        Extra request headers.
    timeout : float
        Per-attempt socket timeout in seconds.
    max_attempts : int
        Total attempts (minimum 1).
    backoff_seconds : float
        Base delay; doubles after each failed attempt.
    """
    if not url:
        return HttpResult(success=False, attempts=0, error="No URL configured")

    if isinstance(payload, dict):
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    elif isinstance(payload, str):
        body = payload.encode("utf-8")
    else:
        body = payload

    request_headers = {
        "Content-Type": "application/json; charset=utf-8",
        "User-Agent": "Sentinel/1.0 (+local-first image analyzer)",
    }
    if headers:
        request_headers.update(dict(headers))

    opener = _build_opener(url)
    attempts = max(1, int(max_attempts))
    last_error: Optional[str] = None
    last_status: Optional[int] = None

    for attempt in range(1, attempts + 1):
        req = request.Request(
            url,
            data=body,
            headers=request_headers,
            method="POST",
        )
        try:
            with opener.open(req, timeout=timeout) as response:
                status = int(getattr(response, "status", 0) or 0)
                text = ""
                try:
                    text = response.read(4096).decode("utf-8", errors="replace")
                except Exception:  # pragma: no cover - defensive
                    text = ""
                return HttpResult(
                    success=200 <= status < 300,
                    status_code=status,
                    attempts=attempt,
                    response_body=text or None,
                )
        except error.HTTPError as exc:
            last_status = int(exc.code)
            last_error = f"HTTP {exc.code}: {exc.reason}"
            if not _should_retry(last_status):
                return HttpResult(
                    success=False,
                    status_code=last_status,
                    attempts=attempt,
                    error=last_error,
                )
        except (error.URLError, TimeoutError, OSError) as exc:
            last_status = None
            last_error = f"Network error: {exc}"
        except Exception as exc:  # pragma: no cover - defensive
            return HttpResult(
                success=False,
                status_code=None,
                attempts=attempt,
                error=f"Unexpected error: {exc}",
            )

        if attempt < attempts:
            time.sleep(backoff_seconds * (2 ** (attempt - 1)))

    return HttpResult(
        success=False,
        status_code=last_status,
        attempts=attempts,
        error=last_error or "Request failed",
    )
