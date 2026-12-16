"""Watch mode — real-time folder monitoring for automatic scanning.

Watches user-selected directories for new/modified images and automatically
runs them through the duplicate + AI detection pipeline. Uses watchdog for
efficient filesystem event monitoring (no polling).

Designed for CPU efficiency: events are debounced and processed in bounded
batches so the UI stays responsive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional
import time
import threading

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler, FileCreatedEvent, FileModifiedEvent

from .image_loader import is_supported_extension, ImageLoadError, load_image, close_image
from .scanner import Scanner


@dataclass
class WatchEvent:
    """A single file system event relevant to image scanning."""

    path: Path
    event_type: str  # "created" | "modified"
    timestamp: float


@dataclass
class WatchState:
    """Running state of the watcher."""

    running: bool = False
    watcher_thread: Optional[threading.Thread] = None
    observer: Optional[Observer] = None
    events: list[WatchEvent] = field(default_factory=list)
    events_lock: threading.Lock = field(default_factory=threading.Lock)
    watch_dirs: list[Path] = field(default_factory=list)
    last_processed: float = 0.0


class ImageEventHandler(FileSystemEventHandler):
    """Watchdog event handler that queues image file events."""

    def __init__(self, callback: Callable[[WatchEvent], None]):
        super().__init__()
        self.callback = callback

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if is_supported_extension(path):
            self.callback(WatchEvent(path=path, event_type="created", timestamp=time.time()))

    def on_modified(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if is_supported_extension(path):
            self.callback(WatchEvent(path=path, event_type="modified", timestamp=time.time()))


class WatchManager:
    """Manages directory watching and automatic processing of new images."""

    def __init__(
        self,
        debounce_seconds: float = 2.0,
        batch_size: int = 10,
    ):
        self.debounce_seconds = debounce_seconds
        self.batch_size = batch_size
        self.state = WatchState()
        self._on_new_images: Optional[Callable[[list[Path]], None]] = None

    def set_on_new_images(self, callback: Callable[[list[Path]], None]) -> None:
        """Register a callback invoked when a batch of new images is ready."""
        self._on_new_images = callback

    def add_watch(self, directory: Path | str) -> None:
        """Add a directory to watch."""
        d = Path(directory)
        if d not in self.state.watch_dirs:
            self.state.watch_dirs.append(d)

    def remove_watch(self, directory: Path | str) -> None:
        """Remove a directory from watching."""
        d = Path(directory)
        if d in self.state.watch_dirs:
            self.state.watch_dirs.remove(d)

    def start(self) -> None:
        """Start watching directories in a background thread."""
        if self.state.running:
            return

        self.state.running = True
        observer = Observer()
        handler = ImageEventHandler(self._on_event)

        for d in self.state.watch_dirs:
            if d.exists():
                observer.schedule(handler, str(d), recursive=True)

        self.state.observer = observer
        observer.start()

        # Start the processing loop in a background thread
        thread = threading.Thread(target=self._process_loop, daemon=True)
        thread.start()
        self.state.watcher_thread = thread

    def stop(self) -> None:
        """Stop watching and processing."""
        self.state.running = False
        if self.state.observer:
            self.state.observer.stop()
            self.state.observer.join()
            self.state.observer = None

    def _on_event(self, event: WatchEvent) -> None:
        """Called by the watchdog handler when a file event occurs."""
        with self.state.events_lock:
            self.state.events.append(event)

    def _process_loop(self) -> None:
        """Debounce and batch events, then invoke the callback."""
        while self.state.running:
            time.sleep(0.5)

            with self.state.events_lock:
                events = list(self.state.events)
                self.state.events.clear()

            if not events:
                continue

            # Debounce: group events by path, keep the latest per path
            latest_by_path: dict[Path, WatchEvent] = {}
            for ev in events:
                latest_by_path[ev.path] = ev

            # Filter out events that happened too recently (debounce)
            now = time.time()
            ready: list[Path] = []
            still_pending: list[WatchEvent] = []

            for ev in latest_by_path.values():
                if now - ev.timestamp >= self.debounce_seconds:
                    ready.append(ev.path)
                else:
                    still_pending.append(ev)

            # Re-queue pending events
            with self.state.events_lock:
                self.state.events.extend(still_pending)

            if ready and self._on_new_images:
                # Deduplicate and limit batch size
                unique_paths = list(dict.fromkeys(ready))[: self.batch_size]
                self._on_new_images(unique_paths)

    def get_stats(self) -> dict:
        """Return watcher statistics for UI display."""
        with self.state.events_lock:
            pending = len(self.state.events)
        return {
            "running": self.state.running,
            "watch_dirs": [str(d) for d in self.state.watch_dirs],
            "pending_events": pending,
        }
