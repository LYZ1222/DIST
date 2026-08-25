#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_DIR="${PROJECT_DIR}/.conda-env"
DATA_DIR="${DIST_DATA_DIR:-${PROJECT_DIR}/data/breast_cancer}"
OUTPUT_DIR="${DIST_OUTPUT_DIR:-${PROJECT_DIR}/outputs}"
DEVICE="${DIST_DEVICE:-}"

cd "${PROJECT_DIR}"

CONDA_EXE="$(command -v conda || true)"
if [[ -z "${CONDA_EXE}" ]]; then
  for candidate in "${HOME}/miniconda3/bin/conda" "${HOME}/anaconda3/bin/conda"; do
    if [[ -x "${candidate}" ]]; then
      CONDA_EXE="${candidate}"
      break
    fi
  done
fi
if [[ -z "${CONDA_EXE}" ]]; then
  echo "Conda is required. Install Miniconda or Anaconda and run this script again." >&2
  exit 1
fi

for required_file in \
  "${DATA_DIR}/51654728_filtered_feature_bc_matrix.h5" \
  "${DATA_DIR}/51654650_metadata.tsv" \
  "${DATA_DIR}/spatial/51654668_tissue_positions_list.csv"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Missing input file: ${required_file}" >&2
    echo "See data/README.md or set DIST_DATA_DIR to the dataset directory." >&2
    exit 1
  fi
done

if [[ ! -x "${ENV_DIR}/bin/python" ]]; then
  "${CONDA_EXE}" env create --prefix "${ENV_DIR}" --file "${PROJECT_DIR}/environment.yml"
fi

COMMAND=(
  python "${PROJECT_DIR}/run_dist_10x_breast_cancer.py"
  --data-dir "${DATA_DIR}"
  --output-dir "${OUTPUT_DIR}"
)
if [[ -n "${DEVICE}" ]]; then
  COMMAND+=(--device "${DEVICE}")
fi

"${CONDA_EXE}" run --no-capture-output --prefix "${ENV_DIR}" "${COMMAND[@]}" "$@"
