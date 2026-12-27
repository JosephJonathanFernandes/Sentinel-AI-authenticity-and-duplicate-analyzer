---
name: train-evaluate-model
description: Train, evaluate, and promote Sentinel's local CPU AI-image classifier honestly with train_ai.py, including CIFAKE data caveats, cross-generator evaluation, robustness testing, and backup-protected promotion. Use for training, fine-tuning, benchmark, robustness, or AI metric work.
---

# Train and evaluate the model

1. **Prepare the environment and follow honesty invariants.** From the repo root set `$env:PYTHONPATH = (Split-Path (Get-Location))` so `sentinel.app.*` imports resolve for `train_ai.py` (see `AGENTS.md`). Apply the `AGENTS.md` rules for local CPU-only work, the `uncertain` band and three labels, and no fabricated metrics or 100% certainty claims.
2. **Smoke-test the pipeline.** Run `python train_ai.py --epochs 10` with synthetic data to validate the pipeline without downloads. Check the saved checkpoint path and validation output.
3. **Verify real data before training.** `python train_ai.py --download-cifake --data-dir ./cifake --epochs 20` uses the default download URL, which has not been verified to contain actual images. Inspect the resulting `real/` and `fake/` folders; only use `python train_ai.py --download-cifake --cifake-url <URL> --data-dir ./cifake --epochs 20` after confirming the source and license. Never report a dataset as ready when folders are empty or contain a repository snapshot.
4. **Train on prepared real data.** Run `python train_ai.py --real-data --data-dir ./cifake --epochs 20`. For generalization checks, run `python train_ai.py --real-data --data-dir ./cifake --cross-generator --train-gens stable_diffusion dall_e --test-gens midjourney --epochs 20` and report the held-out-generator results as measured.
5. **Run robustness checks.** Run `python train_ai.py --real-data --data-dir ./cifake --robustness --robustness-data-dir ./cifake/test` and compare degraded-transform results honestly rather than cherry-picking the best case.
6. **Fine-tune and promote safely.** The Fine-Tuning page and `app/ai_detection/finetune.py` save a new checkpoint; follow the `AGENTS.md` promotion/backup rules and never silently overwrite `models/ai_classifier.pt`. Inspect class balance and validation metrics before proposing promotion.
7. **Use benchmarks only as measurements.** `python benchmark.py` and `python demo.py` exercise CPU performance/end-to-end flow; report what they print without extrapolating. Do not commit the runtime artifacts listed in `AGENTS.md`.
8. **Verify code changes.** If you changed training, inference, evaluation, or UI code, run the `verify-changes` skill before finishing.
