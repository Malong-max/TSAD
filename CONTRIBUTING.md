# Contributing

## Project contributors

All project contributors are affiliated with Shanghai University, China, and are listed in the requested project order:

1. **Kewei Yang (杨可薇)** — 914273062@qq.com
2. **Longshuo Ma (马龙硕)** — mls_0220@qq.com
3. **Xin Liu (刘欣)** — 3255809266@qq.com

For multi-author changes, include a `Co-authored-by: Name <email>` trailer for each contributing author. Use an email associated with that author's GitHub account so GitHub can associate the contribution correctly. Contributor attribution does not grant repository access permissions.

## Reporting issues and proposing changes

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
