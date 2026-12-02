# Installation and compatibility

The research wrappers resolve `gaussian-splatting/` relative to the TSAD root and import its `scene`, `utils`, `arguments`, `gaussian_renderer`, and `train` modules. Keep that folder name and location unchanged.

Training requires upstream CUDA extensions, including `diff_gaussian_rasterization` and `simple_knn`. Evaluation additionally imports the upstream `lpipsPyTorch` implementation and may download perceptual-network weights on first use. Install the upstream environment and recursively initialize its dependencies before running TSAD.

The archive did not include the original Python, PyTorch, CUDA, driver, compiler, or upstream commit identifiers. Consequently, the additional requirements file is an import inventory rather than a reproducible lockfile. No tested CUDA/PyTorch compatibility matrix is asserted.

Before an archival release, retrieve the original environment and upstream revision. Record:

```bash
python --version
python -m pip freeze > environment-freeze.txt
nvidia-smi > gpu-environment.txt
git -C gaussian-splatting rev-parse HEAD > upstream-commit.txt
```

Keep environment records with the experiment artifacts and inspect them for private package URLs or local paths before sharing. Pin the upstream revision and all resolved packages once the target machine successfully completes training and evaluation.

The source contains Windows examples and local historical paths in comments and exploratory utilities. The README uses POSIX shell line continuation. On Windows, run single-line equivalents or use the continuation syntax appropriate to the chosen shell.
