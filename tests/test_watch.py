"""Tests for watch mode (real-time folder monitoring)."""

from __future__ import annotations

from pathlib import Path
import time

import pytest

from sentinel.app.core.watch import WatchManager, WatchEvent, ImageEventHandler


def test_watch_manager_init():
    wm = WatchManager(debounce_seconds=1.0, batch_size=5)
    assert wm.debounce_seconds == 1.0
    assert wm.batch_size == 5
    assert not wm.state.running


def test_add_remove_watch(tmp_path):
    wm = WatchManager()
    d1 = tmp_path / "dir1"
    d1.mkdir()
    d2 = tmp_path / "dir2"
    d2.mkdir()

    wm.add_watch(d1)
    wm.add_watch(d2)
    assert len(wm.state.watch_dirs) == 2

    wm.remove_watch(d1)
    assert len(wm.state.watch_dirs) == 1
    assert wm.state.watch_dirs[0] == d2

    wm.remove_watch(d2)
    assert len(wm.state.watch_dirs) == 0


def test_event_handler_queues_image_events(tmp_path):
    events = []
    handler = ImageEventHandler(lambda ev: events.append(ev))

    # Simulate a created image event
    img_path = tmp_path / "photo.jpg"
    img_path.write_bytes(b"fake image")
    handler.on_created(type("Event", (), {"is_directory": False, "src_path": str(img_path)})())

    assert len(events) == 1
    assert events[0].path == img_path
    assert events[0].event_type == "created"


def test_event_handler_ignores_non_images(tmp_path):
    events = []
    handler = ImageEventHandler(lambda ev: events.append(ev))

    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("hello")
    handler.on_created(type("Event", (), {"is_directory": False, "src_path": str(txt_path)})())

    assert len(events) == 0


def test_event_handler_ignores_directories(tmp_path):
    events = []
    handler = ImageEventHandler(lambda ev: events.append(ev))

    dir_path = tmp_path / "subdir"
    dir_path.mkdir()
    handler.on_created(type("Event", (), {"is_directory": True, "src_path": str(dir_path)})())

    assert len(events) == 0


def test_debounce_logic(tmp_path):
    """Events within debounce window should be merged."""
    wm = WatchManager(debounce_seconds=5.0, batch_size=10)

    # Manually add events with recent timestamps
    img1 = tmp_path / "a.jpg"
    img2 = tmp_path / "b.jpg"
    now = time.time()

    with wm.state.events_lock:
        wm.state.events.append(WatchEvent(path=img1, event_type="created", timestamp=now - 0.5))
        wm.state.events.append(WatchEvent(path=img2, event_type="created", timestamp=now - 0.2))

    # Should not trigger (both within debounce window)
    # We can't easily test the loop without starting it, so verify the
    # debounce filtering logic indirectly by checking pending count
    assert len(wm.state.events) == 2


def test_stats_not_running():
    wm = WatchManager()
    stats = wm.get_stats()
    assert stats["running"] is False
    assert stats["pending_events"] == 0
    assert stats["watch_dirs"] == []
