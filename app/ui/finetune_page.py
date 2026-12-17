"""Fine-Tuning page — train the AI detector on your own labelled images.

Lets a user point Sentinel at a folder of labelled images, preview the class
balance, fine-tune the existing checkpoint on CPU, inspect validation metrics,
and explicitly promote the result to the active model (with an automatic
backup of the previous checkpoint).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from sentinel.app.config import MODELS_DIR, settings
from sentinel.app.ai_detection.finetune import (
    FineTuneConfig,
    collect_labeled_dataset,
    fine_tune,
    promote_model,
)


def render_finetune_page() -> None:
    st.title("Fine-Tuning")
    st.markdown(
        "Improve the AI detector on **your own** labelled images. Fine-tuning "
        "starts from the existing checkpoint, runs on CPU, and saves to a new "
        "file. Promoting the result to the active model is a separate, explicit "
        "step that backs up the previous checkpoint."
    )

    active_path = Path(settings.ai_model_path)
    fine_tuned_default = MODELS_DIR / "ai_classifier_finetuned.pt"

    c1, c2, c3 = st.columns(3)
    c1.metric("Active model", "Present" if active_path.exists() else "Not trained")
    c2.metric(
        "Fine-tuned checkpoint", "Present" if fine_tuned_default.exists() else "None"
    )
    c3.metric("Device", "CPU")

    if not active_path.exists():
        st.warning(
            "No baseline model found. Fine-tuning can still run from scratch, "
            "but results will be much better after training a baseline with "
            "`python train_ai.py`."
        )

    st.divider()
    st.subheader("1. Labelled data")
    st.markdown(
        "Expected layout (aliases are case-insensitive):\n\n"
        "```\n"
        "my_labels/\n"
        "  real/            # authentic / camera images\n"
        "  fake/            # AI-generated images\n"
        "```\n\n"
        "You can also use `authentic/` + `ai_generated/`, nest the classes "
        "under `train/`, and provide an optional `val/` folder. If no `val/` "
        "folder exists, a deterministic validation split is created."
    )

    data_dir = st.text_input(
        "Labelled dataset folder",
        placeholder="e.g. C:\\Users\\Joseph\\Pictures\\my_labels",
        help="Folder containing real/ and fake/ (or authentic/ and ai_generated/).",
    )

    if data_dir:
        try:
            preview = collect_labeled_dataset(data_dir)
        except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
            st.error(str(exc))
        else:
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric("Training images", preview.train_count)
            cc2.metric("Validation images", preview.val_count)
            cc3.metric("Validation source", preview.val_source)

            counts = preview.class_counts
            st.write("**Class balance (training)**")
            st.bar_chart(counts)

            authentic = counts.get("authentic", 0)
            synthetic = counts.get("ai_generated", 0)
            smaller = min(authentic, synthetic)
            larger = max(authentic, synthetic)
            if smaller == 0:
                st.error("Both classes need at least one training image.")
            elif larger / smaller > 3:
                st.warning(
                    "The classes are imbalanced (more than 3:1). Training uses "
                    "a class-balanced loss, but adding more of the smaller "
                    "class will improve results."
                )
            else:
                st.success("Dataset looks usable for fine-tuning.")

    st.divider()
    st.subheader("2. Training settings")

    col1, col2, col3 = st.columns(3)
    with col1:
        epochs = st.number_input("Epochs", min_value=1, max_value=50, value=3)
        lr = st.number_input(
            "Learning rate",
            min_value=1e-5,
            max_value=1e-2,
            value=2e-4,
            step=1e-5,
            format="%.5f",
        )
    with col2:
        batch_size = st.number_input("Batch size", min_value=1, max_value=128, value=16)
        val_fraction = st.number_input(
            "Validation fraction (when no val/ folder)",
            min_value=0.05,
            max_value=0.5,
            value=0.2,
            step=0.05,
        )
    with col3:
        freeze_features = st.checkbox(
            "Freeze feature extractor",
            value=False,
            help=(
                "Train only the classifier head. Faster and less prone to "
                "overfitting on small datasets."
            ),
        )
        image_size = st.number_input(
            "Input size",
            min_value=32,
            max_value=256,
            value=settings.ai_image_size,
            step=32,
            help="Must match the size used for inference (128 by default).",
        )

    output_path = st.text_input(
        "Output checkpoint",
        value=str(fine_tuned_default),
        help="Fine-tuning never overwrites the active model by default.",
    )

    confirmed = st.checkbox(
        "I confirm the labels in this folder are correct and I have the right "
        "to use these images.",
        value=False,
    )

    run_disabled = not (data_dir and confirmed)
    run_btn = st.button(
        "Start fine-tuning",
        type="primary",
        disabled=run_disabled,
        use_container_width=True,
    )

    if run_btn:
        config = FineTuneConfig(
            data_dir=data_dir,
            output_path=output_path,
            epochs=int(epochs),
            lr=float(lr),
            batch_size=int(batch_size),
            val_fraction=float(val_fraction),
            freeze_features=bool(freeze_features),
            image_size=int(image_size),
        )

        progress_bar = st.progress(0)
        status_text = st.empty()

        def on_epoch(epoch: int, total: int, metrics: dict) -> None:
            progress_bar.progress(min(int(epoch / max(total, 1) * 100), 100))
            status_text.text(
                f"Epoch {epoch}/{total} — train loss {metrics['train_loss']:.4f}, "
                f"val loss {metrics['val_loss']:.4f}, val acc {metrics['val_acc']:.1%}"
            )

        with st.spinner("Fine-tuning on CPU..."):
            result = fine_tune(config, progress_callback=on_epoch)

        progress_bar.progress(100 if result.success else 0)
        status_text.text(
            "Fine-tuning complete." if result.success else "Fine-tuning failed."
        )
        st.session_state["finetune_result"] = result

    # ---- results (persisted across reruns) --------------------------------
    result = st.session_state.get("finetune_result")
    if result is not None:
        st.divider()
        st.subheader("3. Results")

        if result.error:
            st.error(result.error)
        if result.warning:
            st.warning(result.warning)

        if result.success:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Validation accuracy", f"{result.metrics.get('accuracy', 0):.1%}")
            m2.metric("Precision", f"{result.metrics.get('precision', 0):.1%}")
            m3.metric("Recall", f"{result.metrics.get('recall', 0):.1%}")
            roc = result.metrics.get("roc_auc")
            m4.metric("ROC-AUC", f"{roc:.3f}" if roc is not None else "n/a")

            st.caption(
                f"Trained on {result.train_count} images, validated on "
                f"{result.val_count}. Base model loaded: "
                f"{'yes' if result.base_model_loaded else 'no'}. "
                f"Checkpoint: `{result.output_path}`"
            )

            if result.history:
                st.dataframe(result.history, use_container_width=True, hide_index=True)
                st.line_chart(
                    {
                        "train loss": [h["train_loss"] for h in result.history],
                        "val loss": [h["val_loss"] for h in result.history],
                    }
                )

            st.info(
                "Metrics come from a held-out validation split. Small personal "
                "datasets can produce optimistic or unstable numbers — always "
                "review predictions on fresh images."
            )

            st.divider()
            st.subheader("4. Promote to active model")
            st.markdown(
                "Promotion copies the fine-tuned checkpoint over the active "
                "model. The current active checkpoint is backed up to "
                "`models/backups/` first."
            )
            promote_confirm = st.checkbox(
                "Replace the active model with this fine-tuned checkpoint",
                value=False,
            )
            if st.button(
                "Promote checkpoint",
                type="secondary",
                disabled=not promote_confirm,
            ):
                promotion = promote_model(result.output_path)
                if promotion.success:
                    st.success(f"Active model updated: `{promotion.active_path}`")
                    if promotion.backup_path:
                        st.caption(
                            f"Previous model backed up to `{promotion.backup_path}`"
                        )
                else:
                    st.error(promotion.error or "Promotion failed.")

    st.divider()
    st.caption(
        "Fine-tuning runs entirely on this machine. No images or labels are "
        "uploaded anywhere."
    )
