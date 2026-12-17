"""Tests for webhook notifications and the shared HTTP helper."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sentinel.app.core.http_utils import post_json
from sentinel.app.core.notifications import (
    WebhookConfig,
    WebhookNotifier,
    quarantine_payload,
    redact_payload,
    scan_completed_payload,
)


class _CaptureHandler(BaseHTTPRequestHandler):
    received: list[dict] = []
    status: int = 200

    def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        type(self).received.append(
            {
                "body": body,
                "headers": {k.lower(): v for k, v in self.headers.items()},
                "path": self.path,
            }
        )
        self.send_response(type(self).status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"ok": true}')

    def log_message(self, *args):  # silence test output
        return


@pytest.fixture
def webhook_server():
    _CaptureHandler.received = []
    _CaptureHandler.status = 200
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/hook"
    try:
        yield url, _CaptureHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_redact_payload_removes_paths_by_default():
    payload = {
        "count": 3,
        "path": "C:/secret/a.jpg",
        "source_path": "C:/secret/a.jpg",
        "directory": "C:/secret",
        "file_name": "a.jpg",
        "nested": {"destination_path": "D:/q/a.jpg", "label": "ai"},
        "image_a": {"path": "C:/a.jpg"},
        "items": [{"path": "C:/b.jpg", "confidence": 0.9}],
    }
    cleaned = redact_payload(payload)
    assert cleaned == {
        "count": 3,
        "nested": {"label": "ai"},
        "items": [{"confidence": 0.9}],
    }


def test_redact_payload_can_keep_paths():
    payload = {"path": "C:/a.jpg", "count": 1}
    assert redact_payload(payload, include_paths=True) == payload


def test_payload_builders_include_counts():
    payload = scan_completed_payload(
        scan_id="abc",
        directory="C:/pics",
        images_found=10,
        images_processed=9,
        exact_groups=2,
        near_duplicate_pairs=4,
        potential_savings_bytes=1024,
    )
    assert payload["images_found"] == 10
    assert payload["potential_savings_mb"] == 0.0

    q = quarantine_payload(source_path="C:/a.jpg", destination_path="D:/q/a.jpg")
    assert q["source_path"] == "C:/a.jpg"


def test_disabled_webhook_is_skipped():
    notifier = WebhookNotifier(
        WebhookConfig(url="http://127.0.0.1:1/hook", enabled=False)
    )
    result = notifier.send("test", {"x": 1})
    assert result.success is False
    assert result.skipped is True
    assert result.error


def test_no_url_is_skipped():
    notifier = WebhookNotifier(WebhookConfig(url="", enabled=True))
    result = notifier.send("test", {"x": 1})
    assert result.skipped is True


def test_send_delivers_signed_envelope(webhook_server):
    url, handler = webhook_server
    notifier = WebhookNotifier(
        WebhookConfig(url=url, secret="top-secret", enabled=True, max_attempts=1)
    )

    result = notifier.send(
        "scan_completed",
        {"images_found": 5, "directory": "C:/private"},
    )

    assert result.success is True
    assert result.attempts == 1
    assert result.status_code == 200
    assert len(handler.received) == 1

    request = handler.received[0]
    envelope = json.loads(request["body"])
    assert envelope["event"] == "scan_completed"
    assert envelope["source"] == "sentinel"
    assert envelope["data"] == {"images_found": 5}  # directory redacted

    expected = hmac.new(b"top-secret", request["body"], hashlib.sha256).hexdigest()
    assert request["headers"]["x-sentinel-signature"] == f"sha256={expected}"
    assert request["headers"]["x-sentinel-event"] == "scan_completed"


def test_send_without_secret_has_no_signature(webhook_server):
    url, handler = webhook_server
    notifier = WebhookNotifier(WebhookConfig(url=url, enabled=True, max_attempts=1))
    result = notifier.send("test", {"x": 1})

    assert result.success is True
    assert "x-sentinel-signature" not in handler.received[0]["headers"]


def test_send_can_include_paths(webhook_server):
    url, handler = webhook_server
    notifier = WebhookNotifier(WebhookConfig(url=url, enabled=True, max_attempts=1))
    result = notifier.send("test", {"path": "C:/a.jpg"}, include_paths=True)

    assert result.success is True
    envelope = json.loads(handler.received[0]["body"])
    assert envelope["data"]["path"] == "C:/a.jpg"


def test_retries_on_server_error(webhook_server):
    url, handler = webhook_server
    handler.status = 500
    notifier = WebhookNotifier(
        WebhookConfig(
            url=url,
            enabled=True,
            max_attempts=3,
            backoff_seconds=0.0,
        )
    )

    result = notifier.send("test", {"x": 1})

    assert result.success is False
    assert result.attempts == 3
    assert len(handler.received) == 3


def test_does_not_retry_client_error(webhook_server):
    url, handler = webhook_server
    handler.status = 400
    notifier = WebhookNotifier(
        WebhookConfig(url=url, enabled=True, max_attempts=3, backoff_seconds=0.0)
    )

    result = notifier.send("test", {"x": 1})

    assert result.success is False
    assert result.attempts == 1
    assert len(handler.received) == 1


def test_send_async_invokes_callback(webhook_server):
    url, handler = webhook_server
    notifier = WebhookNotifier(WebhookConfig(url=url, enabled=True, max_attempts=1))
    results = []

    thread = notifier.send_async("test", {"x": 1}, on_complete=results.append)
    thread.join(timeout=10)

    assert not thread.is_alive()
    assert len(handler.received) == 1
    assert len(results) == 1
    assert results[0].success is True


def test_post_json_rejects_empty_url():
    result = post_json("", {"x": 1})
    assert result.success is False
    assert result.attempts == 0


def test_post_json_supports_bytes(webhook_server):
    url, handler = webhook_server
    result = post_json(url, b'{"raw":true}', max_attempts=1)
    assert result.success is True
    assert json.loads(handler.received[0]["body"]) == {"raw": True}
