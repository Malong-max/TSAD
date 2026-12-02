# Contributing

Report the TSAD and upstream commits, operating system, Python/PyTorch/CUDA versions, GPU, full command, expected behavior, actual behavior, and a minimal relevant log excerpt. Exclude credentials and private datasets.

Keep changes focused and explain their effect on the method and experimental protocol. Changes to densification, data splits, rendering resolution, masks, or metrics should include a controlled comparison and updated reproducibility notes. Follow the existing source conventions; document user-facing workflows in English.

Run source checks before submitting:

```bash
python -m compileall -q src
bash -n src/run_pose_sweep.sh
bash -n src/run_step3_tail.sh
bash -n src/run_dir1.sh
```

These are syntax checks only. CUDA behavior must be validated separately on a suitable machine. Do not commit datasets, checkpoints, generated results, environments, or secrets.
