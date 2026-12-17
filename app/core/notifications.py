"""Opt-in webhook notifications for automation and integrations.

Sentinel is local-first, so webhooks are **disabled by default** and must be
explicitly configured (environment variables or ``Settings``).  When enabled,
a small metadata-only JSON envelope is POSTed to the user's endpoint on events
such as a completed scan or a quarantine action.

Guarantees
----------
* No image bytes are ever sent — payloads contain counts and labels only.
* Absolute file paths are redacted unless the caller explicitly opts in.
* Delivery failures are reported, never raised, so a broken endpoint cannot
  interrupt a scan.
* Requests can be signed with HMAC-SHA256 using ``webhook_secret``.  The
  signature is sent in the ``X-Sentinel-Signature`` header as
  ``sha256=<hex>``.

Example endpoint configuration::

    $env:SENTINEL_WEBHOOK_ENABLED = "true"
    $env:SENTINEL_WEBHOOK_URL = "https://example.internal/hooks/sentinel"
    $env:SENTINEL_WEBHOOK_SECRET = "shared-secret"
"""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from .http_utils import HttpResult, post_json

SCHEMA_VERSION = 1

# Payload keys that can identify files on disk.  Redacted by default.
PATH_KEYS = {
    "path",
    "paths",
    "directory",
    "file_name",
    "filename",
    "source_path",
    "destination_path",
    "image_a",
    "image_b",
}


@dataclass
class WebhookConfig:
    """Runtime webhook configuration."""

    url: str = ""
    secret: str = ""
    enabled: bool = False
    timeout: float = 5.0
    max_attempts: int = 3
    backoff_seconds: float = 0.5

    @classmethod
    def from_settings(cls, settings_obj: Any | None = None) -> "WebhookConfig":
        if settings_obj is None:
            from ..config import settings as settings_obj  # local import avoids cycle
        return cls(
            url=getattr(settings_obj, "webhook_url", "") or "",
            secret=getattr(settings_obj, "webhook_secret", "") or "",
            enabled=bool(getattr(settings_obj, "webhook_enabled", False)),
            timeout=float(getattr(settings_obj, "webhook_timeout", 5.0)),
            max_attempts=int(getattr(settings_obj, "webhook_max_attempts", 3)),
        )


@dataclass
class DeliveryResult:
    """Outcome of one webhook delivery attempt."""

    success: bool
    event: str
    attempts: int = 0
    status_code: Optional[int] = None
    error: Optional[str] = None
    skipped: bool = False
    delivery_id: str = ""


def redact_payload(value: Any, include_paths: bool = False) -> Any:
    """Recursively remove file-identifying keys from a payload.

    Missing/broken payload structures are returned unchanged rather than
    raising, because redaction must never make a notification fail.
    """
    if include_paths:
        return value
    if isinstance(value, dict):
        cleaned: dict = {}
        for key, item in value.items():
            key_str = str(key)
            if key_str in PATH_KEYS or key_str.endswith("_path"):
                continue
            cleaned[key_str] = redact_payload(item, include_paths=False)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact_payload(item, include_paths=False) for item in value]
    return value


class WebhookNotifier:
    """Builds and delivers signed, metadata-only webhook events."""

    def __init__(self, config: WebhookConfig | None = None):
        self.config = config or WebhookConfig.from_settings()

    # ---- configuration ----------------------------------------------------
    @property
    def is_configured(self) -> bool:
        return bool(self.config.enabled and self.config.url)

    # ---- signing ----------------------------------------------------------
    def sign(self, body: bytes) -> Optional[str]:
        if not self.config.secret:
            return None
        digest = hmac.new(
            self.config.secret.encode("utf-8"),
            body,
            hashlib.sha256,
        ).hexdigest()
        return f"sha256={digest}"

    def build_envelope(
        self,
        event: str,
        payload: dict,
        *,
        include_paths: bool = False,
        delivery_id: str | None = None,
    ) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "source": "sentinel",
            "event": event,
            "delivery_id": delivery_id or uuid.uuid4().hex,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "data": redact_payload(payload, include_paths=include_paths),
        }

    # ---- delivery ---------------------------------------------------------
    def send(
        self,
        event: str,
        payload: dict,
        *,
        include_paths: bool = False,
    ) -> DeliveryResult:
        """Send an event synchronously and return the delivery result."""
        delivery_id = uuid.uuid4().hex

        if not self.is_configured:
            return DeliveryResult(
                success=False,
                event=event,
                skipped=True,
                error="Webhooks are not configured or not enabled",
                delivery_id=delivery_id,
            )

        envelope = self.build_envelope(
            event,
            payload,
            include_paths=include_paths,
            delivery_id=delivery_id,
        )
        body = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
        headers = {
            "X-Sentinel-Event": event,
            "X-Sentinel-Delivery": delivery_id,
        }
        signature = self.sign(body)
        if signature:
            headers["X-Sentinel-Signature"] = signature

        result: HttpResult = post_json(
            self.config.url,
            body,
            headers=headers,
            timeout=self.config.timeout,
            max_attempts=self.config.max_attempts,
            backoff_seconds=self.config.backoff_seconds,
        )

        return DeliveryResult(
            success=result.success,
            event=event,
            attempts=result.attempts,
            status_code=result.status_code,
            error=result.error,
            delivery_id=delivery_id,
        )

    def send_async(
        self,
        event: str,
        payload: dict,
        *,
        include_paths: bool = False,
        on_complete: Optional[Callable[[DeliveryResult], None]] = None,
    ) -> threading.Thread:
        """Fire-and-forget delivery in a daemon thread.

        The caller receives the thread so it can join it in tests/shutdown
        paths; normal application code can ignore the return value.
        """

        def _worker() -> None:
            result = self.send(event, payload, include_paths=include_paths)
            if on_complete is not None:
                try:
                    on_complete(result)
                except Exception:  # pragma: no cover - user callback safety
                    pass

        thread = threading.Thread(target=_worker, name="sentinel-webhook", daemon=True)
        thread.start()
        return thread

    def send_test(self) -> DeliveryResult:
        """Deliver a synthetic ``test`` event (used by the UI/API)."""
        return self.send(
            "test",
            {
                "message": "Sentinel webhook test",
                "configured": True,
            },
        )


# ---------------------------------------------------------------------------
# Convenience payload builders (counts only; paths are redacted by default)
# ---------------------------------------------------------------------------
def scan_completed_payload(
    *,
    scan_id: str,
    directory: str,
    images_found: int,
    images_processed: int,
    exact_groups: int,
    near_duplicate_pairs: int,
    potential_savings_bytes: int,
) -> dict:
    return {
        "scan_id": scan_id,
        "directory": directory,
        "images_found": images_found,
        "images_processed": images_processed,
        "exact_groups": exact_groups,
        "near_duplicate_pairs": near_duplicate_pairs,
        "potential_savings_bytes": potential_savings_bytes,
        "potential_savings_mb": round(potential_savings_bytes / (1024 * 1024), 2),
    }


def quarantine_payload(
    *,
    source_path: str,
    destination_path: str,
    reason: str = "",
) -> dict:
    return {
        "source_path": source_path,
        "destination_path": destination_path,
        "reason": reason,
    }
