"""Scan Images page — directory selection, resumable scanning, and progress."""

from __future__ import annotations

from pathlib import Path
import datetime
import time

import streamlit as st

from sentinel.app.core.scanner import Scanner
from sentinel.app.core.image_loader import get_basic_info
from sentinel.app.core.checkpoint import CheckpointStore, new_checkpoint
from sentinel.app.core.notifications import (
    WebhookNotifier,
    scan_completed_payload,
)
from sentinel.app.database.database import get_session, init_db
from sentinel.app.database import repository as repo
from sentinel.app.duplicate_detection.exact_hash import ExactDuplicateEngine
from sentinel.app.duplicate_detection.similarity_engine import SimilarityEngine
from .common import format_size

# Persist progress roughly every N files, and at least every 30 seconds.
_CHECKPOINT_EVERY = 250
_CHECKPOINT_SECONDS = 30.0


def render_scan_page() -> None:
    st.title("Scan Images")
    st.markdown(
        "Select a folder to scan. Sentinel will index all images, compute "
        "SHA-256 hashes, perceptual hashes, and ORB features, then detect "
        "exact and near-duplicates. Processing happens locally."
    )

    # Directory input
    col1, col2 = st.columns([4, 1])
    with col1:
        directory = st.text_input(
            "Folder path",
            value=st.session_state.get("scan_directory", ""),
            placeholder="e.g. C:\\Users\\Joseph\\Pictures",
            help="Enter or paste the full path to an image folder.",
        )
    with col2:
        st.write("")
        scan_btn = st.button("Start scan", type="primary", use_container_width=True)

    resume = st.checkbox(
        "Resume an interrupted scan if one exists for this folder",
        value=True,
        help=(
            "Checkpoints are saved every few hundred files. If a scan is "
            "interrupted, restarting with this option skips files that were "
            "already indexed."
        ),
    )

    if directory:
        st.session_state["scan_directory"] = directory
        path = Path(directory)
        if not path.exists():
            st.error(f"Directory not found: {directory}")
            return
        if not path.is_dir():
            st.error(f"Not a directory: {directory}")
            return

        # Show resumable progress, if any.
        store = CheckpointStore()
        resumable = store.find_resumable(path)
        if resumable is not None:
            st.info(
                f"Saved progress found: {resumable.processed_count} of "
                f"{resumable.total or '?'} files already processed "
                f"({resumable.progress_fraction:.0%}). "
                "Starting a scan will continue from here."
            )
            if st.button("Discard saved progress", type="secondary"):
                store.delete(resumable.scan_id)
                st.success("Saved progress discarded.")
                st.rerun()

        # Show existing images count from DB
        engine = __import__("sentinel.app.ui.common", fromlist=["_get_engine"])._get_engine()
        with get_session(engine) as session:
            existing = repo.count_images(session)
        st.info(f"Database already contains {existing} indexed image(s).")

    if scan_btn:
        if not directory:
            st.error("Please enter a folder path first.")
            return
        _run_scan(directory, resume=resume)


def _run_scan(directory: str, resume: bool = True) -> None:
    """Execute the scan and duplicate detection pipeline.

    Indexing is checkpointed so an interrupted scan can be resumed. The
    duplicate-detection phases are idempotent and always recomputed over the
    full database, so they are safe to run after a resume.
    """
    path = Path(directory)
    engine = __import__("sentinel.app.ui.common", fromlist=["_get_engine"])._get_engine()
    init_db(engine)

    store = CheckpointStore()
    checkpoint = store.find_resumable(path) if resume else None
    if checkpoint is None:
        checkpoint = new_checkpoint(path)

    scan_id = checkpoint.scan_id
    already_processed = checkpoint.processed_count
    processed = checkpoint.valid_images

    # Progress UI
    progress_bar = st.progress(0)
    status_text = st.empty()
    metrics_cols = st.columns(4)
    found_metric = metrics_cols[0].empty()
    processed_metric = metrics_cols[1].empty()
    exact_metric = metrics_cols[2].empty()
    near_metric = metrics_cols[3].empty()

    st.session_state["scan_running"] = True
    st.session_state["scan_progress"] = 0
    st.session_state["scan_total"] = checkpoint.total
    st.session_state["scan_status"] = "running"
    st.session_state["last_scan_id"] = scan_id

    history = None
    try:
        with get_session(engine) as session:
            history = repo.create_scan_history(
                session,
                {
                    "scan_id": scan_id,
                    "directory": str(path),
                    "status": "running",
                },
            )

            scanner = Scanner()
            found = 0

            # Phase 1: discover and index images
            status_text.text("Discovering images...")
            all_paths = list(scanner.discover(path))
            total = len(all_paths)
            checkpoint.total = total
            st.session_state["scan_total"] = total
            found_metric.metric("Images found", total)

            if already_processed:
                st.info(
                    f"Resuming scan {scan_id[:8]} — skipping "
                    f"{already_processed} already-processed file(s)."
                )

            last_save = time.monotonic()
            for p in all_paths:
                found += 1

                if checkpoint.is_processed(p):
                    continue

                info = get_basic_info(p)
                checkpoint.mark_processed(p)

                if not info["is_corrupted"]:
                    repo.upsert_image(
                        session,
                        {
                            "path": str(p),
                            "file_name": p.name,
                            "directory": str(p.parent),
                            "extension": p.suffix.lower(),
                            "size_bytes": info["size_bytes"],
                            "width": info["width"],
                            "height": info["height"],
                            "color_mode": info["mode"],
                            "format": info["format"],
                            "scanned_at": datetime.datetime.now(datetime.timezone.utc),
                        },
                    )
                    processed += 1
                    checkpoint.valid_images = processed

                # Periodic checkpoint + progress updates.
                now = time.monotonic()
                if (
                    found % _CHECKPOINT_EVERY == 0
                    or found == total
                    or (now - last_save) >= _CHECKPOINT_SECONDS
                ):
                    store.save(checkpoint)
                    last_save = now
                    pct = min(int((found / total) * 100), 100) if total else 100
                    progress_bar.progress(pct)
                    status_text.text(
                        f"Indexing {found}/{total} images ({processed} valid)"
                    )
                    processed_metric.metric("Images processed", processed)
                    st.session_state["scan_progress"] = pct

            # Commit indexed rows before running detection.
            session.commit()
            store.save(checkpoint)

            # Phase 2: exact duplicates
            status_text.text("Detecting exact duplicates...")
            exact_groups = ExactDuplicateEngine(session).build_groups(min_group_size=2)
            exact_metric.metric("Exact groups", len(exact_groups))

            # Phase 3: near duplicates
            status_text.text("Detecting near-duplicates...")
            near_edges = SimilarityEngine(session).find_near_duplicates()
            near_metric.metric("Near-dup pairs", len(near_edges))

            savings = sum(g.redundant_size_bytes for g in exact_groups)

            repo.update_scan_history(
                session,
                history,
                {
                    "images_found": found,
                    "images_processed": processed,
                    "exact_groups": len(exact_groups),
                    "near_dup_pairs": len(near_edges),
                    "potential_savings_bytes": savings,
                    "completed_at": datetime.datetime.now(datetime.timezone.utc),
                    "status": "completed",
                },
            )
            session.commit()

        checkpoint.status = "completed"
        checkpoint.valid_images = processed
        store.save(checkpoint)
        store.cleanup_completed(keep=5)

        progress_bar.progress(100)
        status_text.text("Scan complete.")
        st.session_state["scan_running"] = False
        st.session_state["scan_status"] = "completed"
        st.session_state["scan_progress"] = 100

        st.success(
            f"Scan finished: {processed} images indexed, "
            f"{len(exact_groups)} exact duplicate groups, "
            f"{len(near_edges)} near-duplicate pairs, "
            f"{format_size(savings)} potential savings."
        )

        # Opt-in webhook notification (no-op unless configured).
        notifier = WebhookNotifier()
        if notifier.is_configured:
            notifier.send_async(
                "scan_completed",
                scan_completed_payload(
                    scan_id=scan_id,
                    directory=str(path),
                    images_found=found,
                    images_processed=processed,
                    exact_groups=len(exact_groups),
                    near_duplicate_pairs=len(near_edges),
                    potential_savings_bytes=savings,
                ),
            )

        # Navigation hint
        if st.button("View exact duplicates", type="secondary"):
            st.session_state["_nav_target"] = "Exact Duplicates"
            st.rerun()

    except Exception as exc:  # pragma: no cover - defensive UI safety net
        # Mark the checkpoint as interrupted (resumable) rather than failed.
        try:
            checkpoint.status = "interrupted"
            store.save(checkpoint)
        except OSError:
            pass

        st.session_state["scan_running"] = False
        st.session_state["scan_status"] = "failed"
        st.error(
            f"Scan failed: {exc}. Progress has been saved — start the scan "
            "again to resume."
        )
        try:
            if history is not None:
                with get_session(engine) as session:
                    repo.update_scan_history(
                        session,
                        history,
                        {"status": "failed", "error_message": str(exc)},
                    )
                    session.commit()
        except Exception:
            pass
