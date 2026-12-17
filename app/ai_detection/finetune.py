"""User-driven fine-tuning of the AI-generated image detector.

The baseline model is trained from the command line, but most users will
eventually have a folder of images they have labelled themselves.  This module
turns such a folder into a small, CPU-friendly fine-tuning run:

1. Discover a labelled folder (``real/`` + ``fake/`` or ``authentic/`` +
   ``ai_generated/``, optionally nested under ``train/`` and ``val/``).
2. Start from the existing checkpoint when available (transfer learning),
   optionally freezing the convolutional feature extractor.
3. Fine-tune for a few epochs with a low learning rate and class-balanced
   loss, keeping the best validation checkpoint.
4. Save to a *new* file by default.  Promoting it to the active model is a
   separate, explicit step (:func:`promote_model`) that backs up the old one.

Safety
------
* A minimum number of images per class is required; the function refuses to
  train on a single class or a handful of samples.
* The active model is never overwritten unless the caller explicitly asks.
* Results are reported as metrics on a held-out split — never as a claim of
  perfect accuracy.
"""

from __future__ import annotations

import copy
import random
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import MODELS_DIR, settings
from .classifier import LightweightCNN, load_model, save_model
from .dataset import LABEL_AUTHENTIC, LABEL_SYNTHETIC, DatasetSplit
from .preprocessing import ImagePathDataset, get_eval_transform, get_train_transform

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")

CLASS_ALIASES: dict[str, int] = {
    "real": LABEL_AUTHENTIC,
    "authentic": LABEL_AUTHENTIC,
    "camera": LABEL_AUTHENTIC,
    "fake": LABEL_SYNTHETIC,
    "ai": LABEL_SYNTHETIC,
    "ai_generated": LABEL_SYNTHETIC,
    "aigenerated": LABEL_SYNTHETIC,
    "synthetic": LABEL_SYNTHETIC,
}


@dataclass
class FineTuneConfig:
    """Everything needed for one fine-tuning run."""

    data_dir: str
    output_path: str = str(MODELS_DIR / "ai_classifier_finetuned.pt")
    base_model_path: Optional[str] = None  # defaults to settings.ai_model_path
    epochs: int = 3
    lr: float = 2e-4
    batch_size: int = 16
    val_fraction: float = 0.2
    freeze_features: bool = False
    image_size: int = 128
    seed: int = 42
    min_per_class: int = 5
    patience: int = 2


@dataclass
class LabeledDataset:
    """A labelled train/val split discovered on disk."""

    train_images: list[Path] = field(default_factory=list)
    train_labels: list[int] = field(default_factory=list)
    val_images: list[Path] = field(default_factory=list)
    val_labels: list[int] = field(default_factory=list)
    class_counts: dict[str, int] = field(default_factory=dict)
    val_source: str = "split"  # "directory" | "split"

    @property
    def train_count(self) -> int:
        return len(self.train_images)

    @property
    def val_count(self) -> int:
        return len(self.val_images)

    def as_split(self) -> DatasetSplit:
        return DatasetSplit(
            train_images=list(self.train_images),
            train_labels=list(self.train_labels),
            val_images=list(self.val_images),
            val_labels=list(self.val_labels),
            test_images=[],
            test_labels=[],
        )


@dataclass
class FineTuneResult:
    """Outcome of a fine-tuning run."""

    success: bool
    output_path: str = ""
    train_count: int = 0
    val_count: int = 0
    class_counts: dict[str, int] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    base_model_loaded: bool = False
    error: Optional[str] = None
    warning: Optional[str] = None


@dataclass
class PromotionResult:
    """Outcome of promoting a fine-tuned checkpoint to the active model."""

    success: bool
    active_path: str = ""
    backup_path: Optional[str] = None
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Dataset discovery
# ---------------------------------------------------------------------------
def _class_dirs(root: Path) -> dict[int, Path]:
    """Find class directories directly under ``root``."""
    found: dict[int, Path] = {}
    if not root.is_dir():
        return found
    for child in root.iterdir():
        if not child.is_dir():
            continue
        label = CLASS_ALIASES.get(child.name.lower())
        if label is not None and label not in found:
            found[label] = child
    return found


def _images_in(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        p
        for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
    )


def collect_labeled_dataset(
    data_dir: Path | str,
    *,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> LabeledDataset:
    """Discover labelled images and build a train/val split.

    Accepted layouts (aliases are case-insensitive)::

        data_dir/real/*.jpg          data_dir/fake/*.png
        data_dir/authentic/*.jpg     data_dir/ai_generated/*.png
        data_dir/train/real/...      data_dir/train/fake/...
        data_dir/train/...           data_dir/val/...

    When a usable ``val/`` folder exists it is used verbatim; otherwise the
    training images are split deterministically per class.
    """
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Not a directory: {root}")

    base = root / "train" if _class_dirs(root / "train") else root
    train_dirs = _class_dirs(base)
    if len(train_dirs) < 2:
        raise ValueError(
            "Expected at least two class folders (e.g. real/ and fake/, or "
            "authentic/ and ai_generated/) inside the dataset directory."
        )

    val_dirs = _class_dirs(root / "val")
    use_val_dir = len(val_dirs) >= 2

    result = LabeledDataset(val_source="directory" if use_val_dir else "split")
    rng = random.Random(seed)

    for label, directory in sorted(train_dirs.items()):
        images = _images_in(directory)
        rng.shuffle(images)

        if use_val_dir and label in val_dirs:
            val_images = _images_in(val_dirs[label])
        else:
            n_val = int(round(len(images) * max(0.0, min(val_fraction, 0.9))))
            if len(images) >= 2:
                n_val = max(1, min(n_val, len(images) - 1))
            else:
                n_val = 0
            val_images = images[:n_val]
            images = images[n_val:]
            result.val_source = "split"

        result.train_images.extend(images)
        result.train_labels.extend([label] * len(images))
        result.val_images.extend(val_images)
        result.val_labels.extend([label] * len(val_images))

        name = "authentic" if label == LABEL_AUTHENTIC else "ai_generated"
        result.class_counts[name] = result.class_counts.get(name, 0) + len(images)

    return result


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def _compute_metrics(labels: list[int], probabilities: list[float]) -> dict:
    """Compute validation metrics without failing on degenerate splits."""
    if not labels:
        return {}

    preds = [1 if p >= 0.5 else 0 for p in probabilities]
    tp = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds) if y == 1 and p == 0)

    total = len(labels)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    )

    roc_auc: Optional[float] = None
    if len(set(labels)) == 2:
        try:
            from sklearn.metrics import roc_auc_score

            roc_auc = float(roc_auc_score(labels, probabilities))
        except Exception:  # pragma: no cover - defensive
            roc_auc = None

    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
        "support": total,
    }


# ---------------------------------------------------------------------------
# Fine-tuning
# ---------------------------------------------------------------------------
def _evaluate(
    model: LightweightCNN,
    loader: Optional[DataLoader],
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, list[int], list[float]]:
    if loader is None:
        return 0.0, 0.0, [], []

    model.eval()
    loss_total = 0.0
    batches = 0
    correct = 0
    seen = 0
    labels: list[int] = []
    probabilities: list[float] = []

    with torch.no_grad():
        for imgs, targets, _paths, _corrupt in loader:
            imgs = imgs.to(device)
            targets = targets.to(device).unsqueeze(1).float()
            logits = model(imgs)
            loss = criterion(logits, targets)
            loss_total += float(loss.item())

            probs = torch.sigmoid(logits).squeeze(1)
            preds = (probs >= 0.5).long()
            correct += int((preds == targets.squeeze(1).long()).sum().item())
            seen += int(targets.numel())

            labels.extend(int(t) for t in targets.squeeze(1).long().cpu().tolist())
            probabilities.extend(float(p) for p in probs.cpu().tolist())
            batches += 1

    mean_loss = loss_total / max(batches, 1)
    accuracy = correct / max(seen, 1)
    return mean_loss, accuracy, labels, probabilities


def fine_tune(
    config: FineTuneConfig,
    *,
    progress_callback: Optional[Callable[[int, int, dict], None]] = None,
) -> FineTuneResult:
    """Fine-tune the classifier on a user-labelled folder.

    Returns a :class:`FineTuneResult` describing success, metrics, and the
    output checkpoint.  Validation problems are reported in ``error`` rather
    than raised so the UI can display them directly.
    """
    result = FineTuneResult(success=False, output_path=str(config.output_path))

    # ---- validate inputs --------------------------------------------------
    try:
        dataset = collect_labeled_dataset(
            config.data_dir,
            val_fraction=config.val_fraction,
            seed=config.seed,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        result.error = str(exc)
        return result

    result.train_count = dataset.train_count
    result.val_count = dataset.val_count
    result.class_counts = dataset.class_counts

    if dataset.train_count == 0:
        result.error = "No labelled training images were found."
        return result

    counts_by_label: dict[int, int] = {}
    for label in dataset.train_labels:
        counts_by_label[label] = counts_by_label.get(label, 0) + 1
    if len(counts_by_label) < 2:
        result.error = (
            "Training data must contain both authentic and AI-generated images."
        )
        return result
    if min(counts_by_label.values()) < config.min_per_class:
        result.error = (
            f"Need at least {config.min_per_class} images per class; found "
            + ", ".join(
                f"{'authentic' if k == LABEL_AUTHENTIC else 'ai_generated'}={v}"
                for k, v in sorted(counts_by_label.items())
            )
            + "."
        )
        return result

    if config.epochs < 1:
        result.error = "Epochs must be at least 1."
        return result

    device = torch.device("cpu")
    torch.manual_seed(config.seed)
    random.seed(config.seed)

    # ---- model ------------------------------------------------------------
    model = LightweightCNN(input_size=config.image_size)
    base_path = Path(config.base_model_path or settings.ai_model_path)
    if base_path.exists():
        try:
            base_model = load_model(base_path, device=device)
            model.load_state_dict(base_model.state_dict())
            result.base_model_loaded = True
        except Exception as exc:  # incompatible/corrupt checkpoint
            result.warning = (
                f"Could not load base model ({exc}); training from scratch."
            )
    else:
        result.warning = (
            "No base model found; fine-tuning from scratch. Train a baseline "
            "with train_ai.py first for better results."
        )

    model.to(device)

    if config.freeze_features:
        for parameter in model.features.parameters():
            parameter.requires_grad_(False)

    # ---- data -------------------------------------------------------------
    split = dataset.as_split()
    train_ds = ImagePathDataset(
        split.train_images,
        split.train_labels,
        transform=get_train_transform(config.image_size),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=max(1, config.batch_size),
        shuffle=True,
        num_workers=0,
    )

    val_loader: Optional[DataLoader] = None
    if split.val_images:
        val_ds = ImagePathDataset(
            split.val_images,
            split.val_labels,
            transform=get_eval_transform(config.image_size),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=max(1, config.batch_size),
            shuffle=False,
            num_workers=0,
        )

    # Class-balanced loss (AI-generated images are often the minority in a
    # personal collection).
    n_authentic = counts_by_label.get(LABEL_AUTHENTIC, 0)
    n_synthetic = counts_by_label.get(LABEL_SYNTHETIC, 0)
    pos_weight = torch.tensor(
        [max(1.0, n_authentic / max(n_synthetic, 1))],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=config.lr)

    # ---- training loop ----------------------------------------------------
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_counter = 0
    history: list[dict] = []

    try:
        for epoch in range(1, config.epochs + 1):
            model.train()
            if config.freeze_features:
                model.features.eval()

            train_loss = 0.0
            train_correct = 0
            train_seen = 0
            batches = 0

            for imgs, targets, _paths, _corrupt in train_loader:
                imgs = imgs.to(device)
                targets = targets.to(device).unsqueeze(1).float()

                optimizer.zero_grad()
                logits = model(imgs)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

                train_loss += float(loss.item())
                preds = (torch.sigmoid(logits) >= 0.5).long()
                train_correct += int((preds == targets.long()).sum().item())
                train_seen += int(targets.numel())
                batches += 1

            train_loss /= max(batches, 1)
            train_acc = train_correct / max(train_seen, 1)

            val_loss, val_acc, val_labels, val_probs = _evaluate(
                model, val_loader, criterion, device
            )
            if val_loader is None:
                # No held-out split: report training metrics, clearly labelled.
                val_loss, val_acc = train_loss, train_acc

            metrics = {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_acc, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_acc, 4),
            }
            history.append(metrics)
            if progress_callback is not None:
                try:
                    progress_callback(epoch, config.epochs, metrics)
                except Exception:  # pragma: no cover - UI callback safety
                    pass

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= max(1, config.patience):
                    break

        # ---- final metrics on the best weights ---------------------------
        model.load_state_dict(best_state)
        _loss, _acc, val_labels, val_probs = _evaluate(
            model, val_loader, criterion, device
        )
        result.metrics = _compute_metrics(val_labels, val_probs)

        output = Path(config.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        save_model(
            model,
            output,
            metadata={
                "fine_tuned": True,
                "base_model": str(base_path) if result.base_model_loaded else None,
                "train_count": dataset.train_count,
                "val_count": dataset.val_count,
                "class_counts": dataset.class_counts,
                "metrics": result.metrics,
                "frozen_features": config.freeze_features,
                "epochs_run": len(history),
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
        )

        result.success = True
        result.output_path = str(output)
        result.history = history

    except Exception as exc:  # pragma: no cover - defensive
        result.error = f"Fine-tuning failed: {exc}"

    return result


# ---------------------------------------------------------------------------
# Promoting a checkpoint
# ---------------------------------------------------------------------------
def promote_model(
    fine_tuned_path: Path | str,
    active_path: Path | str | None = None,
    backup_dir: Path | str | None = None,
) -> PromotionResult:
    """Copy a fine-tuned checkpoint over the active model, with a backup.

    The previous active checkpoint (if any) is copied to
    ``models/backups/`` before being replaced, so a bad fine-tune can be
    rolled back manually.
    """
    source = Path(fine_tuned_path)
    target = Path(active_path or settings.ai_model_path)
    backups = Path(backup_dir or (MODELS_DIR / "backups"))

    if not source.exists():
        return PromotionResult(
            success=False,
            active_path=str(target),
            error=f"Fine-tuned model not found: {source}",
        )

    backup_path: Optional[Path] = None
    try:
        if target.exists():
            backups.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup_path = backups / f"ai_classifier-{stamp}.pt"
            shutil.copy2(target, backup_path)

        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    except OSError as exc:
        return PromotionResult(
            success=False,
            active_path=str(target),
            backup_path=str(backup_path) if backup_path else None,
            error=f"Promotion failed: {exc}",
        )

    return PromotionResult(
        success=True,
        active_path=str(target),
        backup_path=str(backup_path) if backup_path else None,
    )
