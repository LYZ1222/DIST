# Data layout

Place the public 10X breast cancer files in this directory as follows:

```text
data/breast_cancer/
├── 51654728_filtered_feature_bc_matrix.h5
├── 51654650_metadata.tsv
└── spatial/
    └── 51654668_tissue_positions_list.csv
```

The expression matrix and spatial files are read without modification. The manual annotation is read from the `fine_annot_type` column of `51654650_metadata.tsv` and is used only for evaluation.
