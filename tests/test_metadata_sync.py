"""Tests for metadata-only snapshot export and sync."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from sentinel.app.core.metadata_sync import (
    MetadataSnapshot,
    MetadataSyncClient,
    MetadataSyncConfig,
    build_snapshot,
)
from sentinel.app.database import repository as repo
from sentinel.app.database.database import create_engine_for, get_session, init_db


@pytest.fixture
def db_session(tmp_path):
    engine = create_engine_for(tmp_path / "test.db")
    init_db(engine)
    with get_session(engine) as session:
        yield session
    engine.dispose()


def _make_image(
    session, tmp_path: Path, name: str, *, size: int = 100, sha: str | None = None
):
    path = tmp_path / name
    path.write_bytes(b"x" * size)
    return repo.create_image(
        session,
        {
            "path": str(path),
            "file_name": name,
            "directory": str(tmp_path),
            "extension": path.suffix.lower(),
            "size_bytes": size,
            "width": 64,
            "height": 64,
            "color_mode": "RGB",
            "format": "PNG",
            "sha256": sha,
        },
    )


def _populate(session, tmp_path: Path):
    a = _make_image(session, tmp_path, "a.png", size=100, sha="a" * 64)
    b = _make_image(session, tmp_path, "b.png", size=200, sha="b" * 64)
    repo.set_ai_result(
        session,
        image=a,
        label="ai_generated",
        confidence=0.91,
        model_version="test_v1",
    )
    repo.set_forensic_result(
        session,
        image=a,
        fft_energy_ratio=0.42,
        dct_energy_ratio=0.31,
        noise_residual_std=2.5,
        compression_estimate="jpeg_q75",
    )

    group = repo.create_exact_group(
        session,
        sha256="a" * 64,
        file_count=2,
        total_size_bytes=300,
        redundant_size_bytes=200,
    )
    repo.add_exact_member(session, group, a, is_primary=True)
    repo.add_exact_member(session, group, b, is_primary=False)
    session.commit()
    return a, b


def test_snapshot_excludes_paths_by_default(db_session, tmp_path):
    _populate(db_session, tmp_path)

    snapshot = build_snapshot(db_session)
    payload = snapshot.to_dict()

    assert payload["summary"]["total_images"] == 2
    assert payload["summary"]["includes_paths"] is False
    assert payload["summary"]["ai_labels"] == {"ai_generated": 1}

    for row in payload["images"]:
        assert "path" not in row
        assert "file_name" not in row
        assert "directory" not in row
        assert row["sha256"]  # hashes included by default

    # No accidental binary values anywhere.
    text = snapshot.to_json()
    assert '"bytes":' not in text
    json.loads(text)


def test_snapshot_can_include_paths_and_hashes(db_session, tmp_path):
    _populate(db_session, tmp_path)

    snapshot = build_snapshot(db_session, include_paths=True, include_hashes=False)
    rows = snapshot.images

    assert rows[0]["path"].endswith("a.png")
    assert "file_name" in rows[0]
    assert all("sha256" not in row for row in rows)
    assert all("sha256" not in group for group in snapshot.duplicate_groups)


def test_snapshot_includes_ai_and_forensic_summaries(db_session, tmp_path):
    _populate(db_session, tmp_path)

    snapshot = build_snapshot(db_session)
    by_name = {row["image_id"]: row for row in snapshot.images}
    assert len(by_name) == 2

    enriched = next(row for row in snapshot.images if "ai" in row)
    assert enriched["ai"]["label"] == "ai_generated"
    assert enriched["ai"]["confidence"] == pytest.approx(0.91)
    assert enriched["forensics"]["fft_energy_ratio"] == pytest.approx(0.42)

    group = snapshot.duplicate_groups[0]
    assert group["file_count"] == 2
    assert len(group["member_image_ids"]) == 2


def test_snapshot_checksum_is_stable():
    kwargs = dict(
        generated_at="2024-01-01T00:00:00+00:00",
        images=[{"image_id": 1, "size_bytes": 10}],
        duplicate_groups=[],
        summary={"total_images": 1},
    )
    first = MetadataSnapshot(**kwargs)
    second = MetadataSnapshot(**kwargs)

    assert first.checksum == second.checksum
    assert first.to_dict()["checksum"] == first.checksum
    assert len(first.checksum) == 64


def test_export_to_directory_writes_timestamped_and_latest(db_session, tmp_path):
    _populate(db_session, tmp_path)
    snapshot = build_snapshot(db_session)
    out = tmp_path / "out"

    client = MetadataSyncClient()
    result = client.export_to_directory(snapshot, directory=out)

    assert result.success is True
    assert result.bytes_written > 0
    assert result.checksum == snapshot.checksum

    written = Path(result.destination)
    assert written.exists()
    latest = out / "sentinel-metadata-latest.json"
    assert latest.exists()

    data = json.loads(latest.read_text(encoding="utf-8"))
    assert data["checksum"] == snapshot.checksum
    assert data["summary"]["total_images"] == 2


def test_export_without_destination_is_skipped(tmp_path):
    snapshot = MetadataSnapshot(generated_at="2024-01-01T00:00:00+00:00")
    result = MetadataSyncClient(MetadataSyncConfig()).export_to_directory(snapshot)
    assert result.success is False
    assert result.skipped is True


class _SnapshotHandler(BaseHTTPRequestHandler):
    received: list[dict] = []

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        type(self).received.append(
            {
                "body": body,
                "headers": {k.lower(): v for k, v in self.headers.items()},
            }
        )
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"{}")

    def log_message(self, *args):
        return


@pytest.fixture
def snapshot_server():
    _SnapshotHandler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _SnapshotHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/inventory", _SnapshotHandler
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_push_to_http_sends_checksum_and_token(snapshot_server):
    url, handler = snapshot_server
    snapshot = MetadataSnapshot(
        generated_at="2024-01-01T00:00:00+00:00",
        images=[{"image_id": 1}],
        summary={"total_images": 1},
    )

    client = MetadataSyncClient(MetadataSyncConfig(token="abc123"))
    result = client.push_to_http(snapshot, url=url)

    assert result.success is True
    received = handler.received[0]
    assert received["headers"]["x-sentinel-checksum"] == snapshot.checksum
    assert received["headers"]["authorization"] == "Bearer abc123"
    body = json.loads(received["body"])
    assert body["checksum"] == snapshot.checksum


def test_sync_dispatch_local_and_http(db_session, tmp_path, snapshot_server):
    _populate(db_session, tmp_path)
    snapshot = build_snapshot(db_session)
    client = MetadataSyncClient()

    local = client.sync(snapshot, destination=str(tmp_path / "sync"))
    assert local.success is True

    url, _handler = snapshot_server
    remote = client.sync(snapshot, destination=url)
    assert remote.success is True


def test_sync_without_destination_is_skipped():
    snapshot = MetadataSnapshot(generated_at="2024-01-01T00:00:00+00:00")
    result = MetadataSyncClient(MetadataSyncConfig()).sync(snapshot)
    assert result.success is False
    assert result.skipped is True
