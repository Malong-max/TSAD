# Reproducibility protocol

## Release verification boundary

This release is packaged from the supplied `src.zip`. Dataset files, trained models, masks, original numerical outputs, and the original execution environment were not included. Source-level checks do not establish scientific correctness or reproduce paper tables.

## Required experiment records

For every run, retain the TSAD commit, upstream 3DGS commit, resolved software environment, GPU model and VRAM, full command, scene provenance, COLMAP processing, train/test view identifiers, image directory, effective image resolution, random seeds, iteration count, and method flags. Retain `cfg_args`, training logs, densification logs, evaluation JSON, and mask settings. Report failure and exclusion criteria.

Use identical scene data, held-out views, resolution, background settings, iteration budget, and evaluation settings across baseline, TSAD, and comparator runs. If a memory constraint changes resolution or Gaussian budgets, disclose that change and apply an appropriate matched comparison. Report Gaussian count, training time, peak memory, and rendering speed alongside quality when available; do not infer efficiency from quality alone.

## Main method and variants

The central runner defines A0 as upstream 3DGS and A3 as the complete combined patch. Some historical utilities use other labels. Preserve the actual flags in reported artifacts. For TSAD, inspect `thin_combined_log.json` for installation, iteration tracking, and split events. For the local LAS wrapper, inspect `las_log.json` and activation logs. Do not treat an empty densification log as a completed method experiment.

## Regional metrics

Whole-image PSNR/SSIM/LPIPS and regional fixed-size patch metrics answer different questions. Preserve the evaluator's patch size, patch count, sampling seed, and mask/control construction. Do not compare regional patch scores directly with whole-image literature tables. Keep masks consistent across methods, inspect their alignment and quality, and report empty or invalid regions explicitly. Use view-level paired statistics and report variability when making significance claims; the repository does not supply verified statistical results.

## Outstanding archival metadata

- Confirm paper authors, affiliations, venue/year, and persistent paper identifier.
- Confirm the exact code revision corresponding to each paper table.
- Recover the original upstream revision and environment.
- Confirm comparator provenance and implementation equivalence.
- Confirm rights and the intended license for TSAD-specific code.
- Re-run and archive end-to-end CUDA training and evaluation.
