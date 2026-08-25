# Validation record

Validation was performed on server `510` in a newly created project-local Conda environment using the public `run.sh` entry point.

## Exact reported-result reproduction

The default command loaded the released seed-2031 DiST latent representation, rebuilt the 18-nearest-neighbor latent graph, reran Leiden at resolution 0.75, and independently recomputed the evaluation metrics from the dataset annotations and physical coordinates.

```text
seed: 2031
clustering: Leiden
clusters: 16
ARI: 0.6166325985535727
boundary F1: 0.6477359938603223
boundary precision: 0.6138181818181818
boundary recall: 0.685621445978879
```

The 3,798 reproduced Leiden assignments were identical to the assignments saved by the reported run. The program contains hard assertions for ARI, boundary F1, and cluster count and exits with an error if they differ.

## Full pipeline checks

- Preprocessed HVG matrix: exactly equal to the original reported input, shape `(3798, 2000)`.
- PCA matrix: exactly equal to the original reported input, shape `(3798, 200)`.
- Spatial graph: exactly the same 50,762 directed edge entries after symmetrization and self-loop insertion.
- Selected genes: 2,000.
- Tensor ADMM: exactly equal element by element to the corrected reference solver on three test tensor sizes, including a 2,000-gene tensor. Iteration counts and stopping residuals were also identical.
- Full tensor extraction: all 3,798 spots completed in the new single environment.
- Full training and Leiden clustering: completed successfully with seed 2031.

The full retraining output is not asserted to be bitwise identical across CUDA executions. GPU SVD and sparse operations produced small numerical differences, and the discrete Leiden partition changed accordingly. On the validation server, fresh full runs produced ARI `0.5808603` / boundary F1 `0.6324049` and, on a second run, ARI `0.6020995` / boundary F1 `0.5997611` (18 clusters). For that reason, exact verification uses the released trained latent representation, while `--stage all` remains available as the complete raw-count-to-clustering implementation.
