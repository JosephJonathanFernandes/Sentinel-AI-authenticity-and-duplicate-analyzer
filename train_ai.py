"""Train the lightweight AI-detection classifier.

Supports three data sources:

1. Synthetic data (default) — procedurally generated images, fast, no download.
   Good for pipeline smoke-testing.
2. Real data (--real-data) — CIFAKE-extracted folder with real vs AI-generated
   images.  Use --cross-generator to hold out entire generators from training
   and measure generalization to unseen generators.
3. Download CIFAKE (--download-cifake) — fetch CIFAKE from a public URL,
   organize it, then train on it.

Usage:

    # Synthetic data (smoke test)
    python train_ai.py --epochs 10

    # Download CIFAKE and train on it
    python train_ai.py --download-cifake --data-dir ./cifake --epochs 20

    # Download from a specific URL
    python train_ai.py --download-cifake --cifake-url <URL> --data-dir ./cifake --epochs 20

    # Cross-generator: train on Stable Diffusion + DALL-E, test on Midjourney
    python train_ai.py --real-data --data-dir ./cifake --cross-generator \
        --train-gens stable_diffusion dall_e --test-gens midjourney --epochs 20

    # Run robustness battery after training
    python train_ai.py --real-data --data-dir ./cifake --robustness \
        --robustness-data-dir ./cifake/test
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from sentinel.app.ai_detection.dataset import generate_synthetic_images
from sentinel.app.ai_detection.cifake import load_cifake, manifest_to_split
from sentinel.app.ai_detection.download import download_cifake
from sentinel.app.ai_detection.robustness import RobustnessEngine, TRANSFORMS
from sentinel.app.ai_detection.classifier import LightweightCNN
from sentinel.app.ai_detection.training import train_model
from sentinel.app.ai_detection.inference import AIClassifier
from sentinel.app.ai_detection.evaluation import evaluate_model_on_path
from sentinel.app.config import settings


def _collect_test_images(test_dir: Path | str) -> list[tuple[Path, int]]:
    """Collect (path, label) pairs from a test/{real,fake} folder."""
    test_dir = Path(test_dir)
    pairs: list[tuple[Path, int]] = []
    for cls_name, cls_label in (("real", 0), ("fake", 1)):
        cls_dir = test_dir / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
                pairs.append((p, cls_label))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Sentinel AI-detection classifier")
    parser.add_argument("--data-dir", default="./sentinel_ai_data",
                        help="Directory to store/load dataset")
    parser.add_argument("--model-out", default=str(settings.ai_model_path),
                        help="Path to save the trained model")
    parser.add_argument("--epochs", type=int, default=10, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=settings.ai_batch_size,
                        help="Batch size")
    parser.add_argument("--image-size", type=int, default=settings.ai_image_size,
                        help="Input image size")
    parser.add_argument("--n-per-class", type=int, default=200,
                        help="Synthetic images per class (total across split)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=3, help="Early-stopping patience")

    # Data source selection
    parser.add_argument("--real-data", action="store_true",
                        help="Use real CIFAKE data instead of synthetic")
    parser.add_argument("--cross-generator", action="store_true",
                        help="Hold out test generators from training (cross-gen eval)")
    parser.add_argument("--train-gens", nargs="*", default=None,
                        help="Generator names to include in training")
    parser.add_argument("--test-gens", nargs="*", default=None,
                        help="Generator names to hold out for testing")

    # Robustness
    parser.add_argument("--robustness", action="store_true",
                        help="Run transformation robustness battery after training")
    parser.add_argument("--robustness-data-dir", default=None,
                        help="Directory with test/{real,fake} for robustness testing")

    # CIFAKE download
    parser.add_argument("--download-cifake", action="store_true",
                        help="Download CIFAKE dataset before training")
    parser.add_argument("--cifake-url", default=None,
                        help="Direct CIFAKE download URL (overrides default)")
    parser.add_argument("--force-download", action="store_true",
                        help="Re-download CIFAKE even if directory exists")

    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    # ---- 0. Download CIFAKE (optional) ----
    if args.download_cifake:
        print("[0/4] Downloading CIFAKE dataset ...")
        download_cifake(
            data_dir,
            url=args.cifake_url,
            force=args.force_download,
        )
        print(f"  CIFAKE dataset ready at {data_dir}")

    # ---- 1. Load / generate dataset ----
    if args.real_data:
        print(f"[1/3] Loading CIFAKE dataset from {data_dir} ...")
        manifest = load_cifake(data_dir)
        print(f"    Generators found: {manifest.generators}")
        print(f"    Authentic images: {len(manifest.authentic)}")
        for gen in manifest.generators:
            print(f"    Synthetic ({gen}): {len(manifest.synthetic[gen])}")

        if args.cross_generator:
            train_gens = args.train_gens or []
            test_gens = args.test_gens or (manifest.generators[:1] if manifest.generators else [])
            print(f"    Train generators: {train_gens or 'all'}")
            print(f"    Test generators: {test_gens}")
            split = manifest_to_split(
                manifest,
                train_generators=train_gens or None,
                test_generators=test_gens or None,
                seed=42,
            )
        else:
            split = manifest_to_split(manifest, seed=42)
    else:
        print(f"[1/3] Generating synthetic dataset at {data_dir} ...")
        split = generate_synthetic_images(
            data_dir,
            n_per_class=args.n_per_class,
            image_size=args.image_size,
        )
    print(f"    train={len(split.train_images)} val={len(split.val_images)} "
          f"test={len(split.test_images)}")

    # ---- 2. Train ----
    print(f"[2/4] Training for up to {args.epochs} epochs ...")
    history = train_model(
        split,
        model_path=args.model_out,
        image_size=args.image_size,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
    )
    print(
        f"    done: best_val_loss={history['best_val_loss']:.4f} "
        f"epochs_run={history['epochs_run']}"
    )

    # ---- 3. Evaluate on test split ----
    print("[3/4] Evaluating on test split ...")
    device = torch.device("cpu")
    test_report = evaluate_model_on_path(
        LightweightCNN,
        split.test_images,
        split.test_labels,
        device,
        image_size=args.image_size,
        batch_size=args.batch_size,
    )
    roc_str = f"{test_report.roc_auc:.3f}" if test_report.roc_auc is not None else "N/A"
    print(
        f"    accuracy={test_report.accuracy:.3f} "
        f"precision={test_report.precision:.3f} "
        f"recall={test_report.recall:.3f} "
        f"f1={test_report.f1:.3f} "
        f"roc_auc={roc_str}"
    )
    print(f"    Model saved to {args.model_out}")

    # ---- 4. Robustness battery ----
    if args.robustness:
        robustness_dir = Path(args.robustness_data_dir) if args.robustness_data_dir else data_dir / "test"
        if robustness_dir.exists():
            print("[4/4] Running transformation robustness battery ...")
            pairs = _collect_test_images(robustness_dir)
            print(f"    Robustness test images: {len(pairs)}")
            if pairs:
                classifier = AIClassifier(
                    model_path=args.model_out,
                    image_size=args.image_size,
                    uncertainty_threshold=0.60,
                )
                classifier.load()
                engine = RobustnessEngine(classifier, transforms=TRANSFORMS)
                reports = engine.evaluate_dataset(pairs)

                # Print summary table
                print("\n    Transform             Accuracy  FPR    FNR   Uncertain  AIprob(auth)  AIprob(ai)")
                print("    " + "-" * 80)
                for name in sorted(reports):
                    r = reports[name]
                    print(
                        f"    {name:<20} {r.accuracy:.3f}   {r.fpr:.3f}  {r.fnr:.3f}  "
                        f"{r.uncertain_rate:.3f}     {r.mean_ai_prob_authentic:.3f}      {r.mean_ai_prob_ai:.3f}"
                    )

                # Save reports
                reports_dir = Path(args.model_out).parent / "robustness_reports"
                reports_dir.mkdir(parents=True, exist_ok=True)
                csv_path = reports_dir / "robustness_summary.csv"
                json_path = reports_dir / "robustness_summary.json"
                csv_path.write_text(engine.reports_to_csv(reports))
                json_path.write_text(engine.reports_to_json(reports))
                print(f"\n    Robustness reports saved to {reports_dir}")
        else:
            print(f"[4/4] Skipping robustness: {robustness_dir} not found")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
