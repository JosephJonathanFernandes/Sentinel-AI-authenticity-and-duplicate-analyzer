"""AI Image Detection page — batch classification, results, single inference."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from sentinel.app.config import settings
from sentinel.app.database.database import get_session
from sentinel.app.database import repository as repo
from sentinel.app.ai_detection.inference import AIClassifier, MODEL_VERSION
from sentinel.app.ai_detection.explainability import GradCAMExplainer
from sentinel.app.ai_detection.batch import (
    AIBatchModelUnavailable,
    ai_batch_overview,
    ai_batch_result_as_dict,
    parse_ai_features,
    run_ai_batch,
)
from .common import (
    _get_engine,
    load_preview_image,
    status_badge,
)

_LABEL_FILTERS = {
    "All labels": None,
    "Likely AI-generated": "ai_generated",
    "Likely authentic": "authentic",
    "Uncertain": "uncertain",
}


def render_ai_detection_page() -> None:
    st.title("AI Image Detection")
    st.markdown(
        "Classify images as **likely authentic**, **likely AI-generated**, or "
        "**uncertain**. A model must be trained first (see Settings or run "
        "`python train_ai.py`). All inference runs locally on CPU."
    )

    flash = st.session_state.pop("_ai_flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)

    # Model status
    model_path = Path(settings.ai_model_path)
    model_exists = model_path.is_file()

    c1, c2, c3 = st.columns(3)
    c1.metric("Model file", "Present" if model_exists else "Not trained")
    c2.metric("Input size", f"{settings.ai_image_size} × {settings.ai_image_size}")
    c3.metric("Uncertainty threshold", f"{0.60:.0%}")

    if not model_exists:
        st.warning(
            "No trained model found at `models/ai_classifier.pt`. "
            "Train one with:\n\n`python train_ai.py`\n\n"
            "Note: the default training uses procedurally generated synthetic "
            "images. For research-grade results, point at a real dataset "
            "(e.g. CIFAKE) via `sentinel/app/ai_detection/dataset.py`."
        )

    engine = _get_engine()
    with get_session(engine) as session:
        overview = ai_batch_overview(session, run_limit=5)

    # ---- Batch classification (resumable, local model only) ----------------
    st.divider()
    st.subheader("Batch classification")
    st.markdown(
        "Classify **every indexed image** with the active local model. "
        "Re-running skips images whose file and model are unchanged, so an "
        "interrupted batch resumes where it stopped. Predictions below the "
        "uncertainty threshold stay **uncertain**, and per-image failures are "
        "recorded as errors instead of labels."
    )

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Indexed images", overview["indexed_images"])
    b2.metric("Classified (current)", overview["classified_images"])
    b3.metric("Unclassified", overview["unclassified_images"])
    b4.metric("Batch errors", overview["by_label"].get("error", 0))
    st.caption(
        f"Batch outcomes stored for {overview['batch_results']} of "
        f"{overview['indexed_images']} indexed images."
    )

    with st.expander("Batch options", expanded=False):
        force = st.checkbox(
            "Re-classify even if file and model are unchanged (force)",
            value=False,
            key="ai_batch_force",
        )
        limit = st.number_input(
            "Maximum images to process this run (0 = all)",
            min_value=0,
            value=0,
            step=10,
            key="ai_batch_limit",
        )

    if st.button(
        "Run or resume batch classification",
        type="primary",
        disabled=not model_exists,
    ):
        with get_session(engine) as session:
            try:
                summary = run_ai_batch(
                    session,
                    force=force,
                    limit=int(limit) if limit and limit > 0 else None,
                )
            except AIBatchModelUnavailable as exc:
                st.session_state["_ai_flash"] = ("error", str(exc))
            except Exception as exc:  # pragma: no cover - defensive UI guard
                st.session_state["_ai_flash"] = (
                    "error",
                    f"Batch classification failed: {exc}",
                )
            else:
                st.session_state["_ai_flash"] = (
                    "success",
                    f"Batch classification {summary.status}: processed "
                    f"{summary.processed}, skipped {summary.skipped} unchanged, "
                    f"total {summary.total_images} indexed.",
                )
        st.rerun()

    if not model_exists:
        st.caption(
            "Batch classification is disabled until a trained model exists at "
            f"`{model_path}`."
        )

    recent_runs = overview.get("recent_runs") or []
    if recent_runs:
        with st.expander("Recent batch runs", expanded=False):
            st.dataframe(
                [
                    {
                        "Run": (run.get("run_id") or "")[:12],
                        "Status": run.get("status"),
                        "Model": run.get("model_version") or "—",
                        "Started": run.get("started_at") or "",
                        "Completed": run.get("completed_at") or "",
                        "Indexed": run.get("total_images", 0),
                        "Processed": run.get("processed", 0),
                        "Skipped": run.get("skipped", 0),
                        "AI-generated": (run.get("counts") or {}).get(
                            "ai_generated", 0
                        ),
                        "Authentic": (run.get("counts") or {}).get("authentic", 0),
                        "Uncertain": (run.get("counts") or {}).get("uncertain", 0),
                        "Errors": (run.get("counts") or {}).get("error", 0),
                        "Error message": run.get("error_message") or "",
                    }
                    for run in recent_runs
                ],
                use_container_width=True,
                hide_index=True,
            )

    with get_session(engine) as session:
        error_rows = repo.list_ai_batch_results(session, label="error", limit=100)
        batch_errors = [ai_batch_result_as_dict(row) for row in error_rows]
    if batch_errors:
        with st.expander(f"Batch errors ({len(batch_errors)})", expanded=False):
            st.caption(
                "These images could not be classified. No label was written for "
                "them and they are retried on the next batch run."
            )
            st.dataframe(
                [
                    {
                        "Image": row.get("file_name") or f"#{row['image_id']}",
                        "Path": row.get("path") or "",
                        "Error": row.get("error") or "",
                        "Analyzed": row.get("analyzed_at") or "",
                    }
                    for row in batch_errors
                ],
                use_container_width=True,
                hide_index=True,
            )

    # ---- Current classification results -----------------------------------
    st.divider()
    st.subheader("Classification results")
    with get_session(engine) as session:
        results = repo.get_ai_results(session, limit=1000)

    if not results:
        st.info(
            "No AI classification results yet. Run batch classification above "
            "or classify a single image below."
        )
    else:
        # Summary counts across current labels (batch + single-image results)
        ai_gen = sum(1 for r in results if r.label == "ai_generated")
        auth = sum(1 for r in results if r.label == "authentic")
        unc = sum(1 for r in results if r.label == "uncertain")
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("Likely AI-generated", ai_gen)
        cc2.metric("Likely authentic", auth)
        cc3.metric("Inconclusive", unc)

        selected_filter = st.selectbox(
            "Filter by label",
            options=list(_LABEL_FILTERS.keys()),
            index=0,
            key="ai_results_label_filter",
        )
        selected_label = _LABEL_FILTERS[selected_filter]

        rows = []
        for r in results:
            if selected_label is not None and r.label != selected_label:
                continue
            features = parse_ai_features(r.features_used)
            probability = features.get("ai_probability")
            rows.append(
                {
                    "Image": r.image.file_name if r.image else f"#{r.image_id}",
                    "Label": r.label.replace("_", " ").title(),
                    "Confidence": f"{r.confidence:.0%}",
                    "AI probability": (
                        f"{float(probability):.0%}"
                        if isinstance(probability, (int, float))
                        else "—"
                    ),
                    "Model": r.model_version or "—",
                    "Classified": _timestamp(r.created_at),
                    "Path": r.image.path if r.image else "",
                }
            )
        if rows:
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.info("No classification results match this label filter.")

    # ---- Run inference on a single image ----------------------------------
    st.divider()
    st.subheader("Run inference on an image")
    img_path = st.text_input(
        "Image path",
        placeholder="e.g. C:\\Users\\Joseph\\Pictures\\photo.jpg",
        help="Full path to a single image file.",
    )
    col_run, _col_clear = st.columns([1, 4])
    with col_run:
        run_btn = st.button(
            "Classify",
            type="primary",
            use_container_width=True,
            disabled=not model_exists,
        )

    if run_btn:
        if not img_path:
            st.error("Please enter an image path.")
        else:
            p = Path(img_path)
            if not p.exists():
                st.error(f"File not found: {img_path}")
            else:
                _run_single_inference(p)

    st.divider()
    st.caption(
        "Confidence band: predictions below 60% confidence are labeled "
        '"uncertain" rather than forcing a binary guess. '
        "AI detection is never 100% certain, and forensic, payload, triage, "
        "lineage, or duplicate findings never change AI labels."
    )

    # ---- Grad-CAM explainability ------------------------------------------
    st.divider()
    st.subheader("Explain with Grad-CAM")
    st.caption(
        "Grad-CAM produces a class-activation heatmap showing which image "
        "regions influenced the model's prediction. Heatmaps are computed "
        "from real gradients — they are never fabricated."
    )
    explain_path = st.text_input(
        "Image path for Grad-CAM",
        placeholder="e.g. C:\\Users\\Joseph\\Pictures\\photo.jpg",
        help="Full path to a single image file.",
    )
    col_exp, _col_exp_info = st.columns([1, 4])
    with col_exp:
        explain_btn = st.button(
            "Generate heatmap",
            type="secondary",
            use_container_width=True,
            disabled=not model_exists,
        )

    if explain_btn:
        if not explain_path:
            st.error("Please enter an image path.")
        else:
            ep = Path(explain_path)
            if not ep.exists():
                st.error(f"File not found: {explain_path}")
            else:
                _run_gradcam(ep)


def _timestamp(value) -> str:
    if value is None:
        return ""
    try:
        return value.isoformat(timespec="seconds")
    except (AttributeError, TypeError, ValueError):
        return str(value)


def _run_single_inference(path: Path) -> None:
    """Run AI inference on one image and display the result."""
    classifier = AIClassifier(
        model_path=Path(settings.ai_model_path),
        image_size=settings.ai_image_size,
        uncertainty_threshold=0.60,
    )

    with st.spinner("Classifying..."):
        try:
            result = classifier.predict_path(path)
        except Exception as exc:
            st.error(f"Inference failed: {exc}")
            return

    if result.error:
        st.error(f"Inference failed: {result.error}")
        st.caption("No result was saved because inference failed.")
        return

    # Display result
    col1, col2 = st.columns([1, 2])
    with col1:
        preview = load_preview_image(path, max_size=300)
        if preview:
            st.image(preview, caption=path.name, use_container_width=True)
        else:
            st.caption("(preview unavailable)")

    with col2:
        st.markdown(f"**File:** `{path.name}`")
        st.markdown(f"**Path:** `{path}`")

        label = result.label
        kind = {
            "authentic": "authentic",
            "ai_generated": "ai",
            "uncertain": "uncertain",
        }.get(label, "info")

        st.markdown(
            f"**Classification:** {label.replace('_', ' ').title()}"
        )
        status_badge(label.replace("_", " ").title(), kind)

        st.markdown(f"**Confidence:** {result.confidence:.1%}")
        st.markdown(f"**AI probability:** {result.ai_probability:.1%}")

        if result.uncertain:
            st.info("Result is uncertain — confidence below threshold.")

    # Save to database (upsert current result; never save failed inference)
    try:
        engine = _get_engine()
        with get_session(engine) as session:
            image = repo.get_image_by_path(session, str(path))
            if image is None:
                from sentinel.app.core.image_loader import get_basic_info

                info = get_basic_info(path)
                image = repo.upsert_image(
                    session,
                    {
                        "path": str(path),
                        "file_name": path.name,
                        "directory": str(path.parent),
                        "extension": path.suffix.lower(),
                        "size_bytes": info["size_bytes"],
                        "width": info["width"],
                        "height": info["height"],
                        "color_mode": info["mode"],
                        "format": info["format"],
                        "is_corrupted": info["is_corrupted"],
                        "error_message": info["error_message"],
                        "scanned_at": datetime.now(timezone.utc),
                    },
                )
            features = {
                "ai_probability": float(result.ai_probability),
                "uncertain": bool(result.uncertain),
                "uncertainty_threshold": float(classifier.uncertainty_threshold),
                "source": "single",
            }
            repo.set_ai_result(
                session,
                image=image,
                label=result.label,
                confidence=result.confidence,
                model_version=result.model_version or MODEL_VERSION,
                features_used=json.dumps(features, ensure_ascii=False),
                explanation=(
                    f"AI probability: {result.ai_probability:.3f}; "
                    f"uncertain: {result.uncertain}"
                ),
            )
            session.commit()
        st.success("Result saved to database.")
    except Exception as exc:
        st.warning(f"Could not save to database: {exc}")


def _run_gradcam(path: Path) -> None:
    """Run Grad-CAM explainability on one image and display heatmap."""
    explainer = GradCAMExplainer(
        model_path=Path(settings.ai_model_path),
        image_size=settings.ai_image_size,
    )

    try:
        with st.spinner("Generating Grad-CAM heatmap..."):
            try:
                result = explainer.explain_path(path)
            except Exception as exc:
                st.error(f"Grad-CAM failed: {exc}")
                return

        if result.error:
            st.error(result.error)
            return

        # Display original + heatmap side by side
        col1, col2 = st.columns(2)
        with col1:
            preview = load_preview_image(path, max_size=300)
            if preview:
                st.image(
                    preview,
                    caption=f"Original: {path.name}",
                    use_container_width=True,
                )
            else:
                st.caption("(preview unavailable)")
        with col2:
            if result.overlay is not None:
                # Convert BGR to RGB for Streamlit display
                import cv2

                overlay_rgb = cv2.cvtColor(result.overlay, cv2.COLOR_BGR2RGB)
                st.image(
                    overlay_rgb,
                    caption="Grad-CAM heatmap (α=0.5)",
                    use_container_width=True,
                )
            else:
                st.caption("(heatmap unavailable)")

        # Metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Classification", result.label.replace("_", " ").title())
        c2.metric("AI probability", f"{result.ai_probability:.1%}")
        c3.metric("Confidence", f"{result.confidence:.1%}")

        st.caption(
            "Red/yellow regions contributed most to the prediction; blue regions "
            "contributed least. Heatmap is a gradient-based explanation, not "
            "definitive proof of AI generation."
        )
    finally:
        explainer.close()
