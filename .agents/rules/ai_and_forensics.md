---
trigger: glob
globs: "app/ai_detection/**, app/forensics/**, app/duplicate_detection/**, app/core/lineage.py"
description: "Domain checks for Sentinel AI classification, explanations, forensics, payload scanning, duplicate detection, and lineage."
---

# AI and forensics checks

Apply the analysis invariants in `AGENTS.md`; these are the domain-specific implementation checks:

- Keep label/threshold logic centralized in `app/ai_detection/inference.py` (`authentic`, `ai_generated`, `uncertain`; default `uncertainty_threshold=0.60`). Never bypass the uncertain band in training, evaluation, API, or report paths.
- Explanations in `app/ai_detection/explainability.py` must derive from real model gradients for the loaded model; no stubbed or fabricated heatmaps.
- `app/forensics/payload_scan.py` returns offsets/lengths/signature labels/statistics only, scans within bounded head/tail windows, and never mutates files or exposes raw bytes. Treat appended data and LSB statistics as observations, not verdicts.
- `app/core/lineage.py` operates only on indexed metadata and duplicate links; keep canonical-reference tie-breakers and family ordering deterministic, and describe relation signals as relative observations.
- Training/fine-tuning changes keep CPU-only defaults, save a new checkpoint, and report measured held-out/robustness results with dataset and generator limitations. Promotion remains explicit with a backup.
- Duplicate detection stays independent of AI, forensic, and lineage signals; do not add a combined authenticity score.
