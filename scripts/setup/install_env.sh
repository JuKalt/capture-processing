#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

ENV_NAME="${ENV_NAME:-vci-dataset}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
INSTALL_TORCH="${INSTALL_TORCH:-1}"
TORCH_VERSION="${TORCH_VERSION:-2.14.0}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-}"

usage() {
  cat <<'EOF'
Usage: scripts/setup/install_env.sh [--env-name NAME] [--python VERSION] [--no-torch]

Creates the conda environment for this converter. The MAMMA checkout and its
environment are set up by scripts/setup/setup_mamma_env.sh.

Environment variables:
  ENV_NAME                Conda env name. Default: vci-dataset
  PYTHON_VERSION          Python version. Default: 3.10
  INSTALL_TORCH           Install torch, scipy and smplx. Default: 1
  TORCH_VERSION           PyTorch version. Default: 2.14.0
  TORCH_INDEX_URL         Optional pip index URL for torch wheels, e.g.
                          https://download.pytorch.org/whl/cu121
  MULTIVIEW_DATA_CHECKOUT Multiview Data checkout to install in editable mode.
                          Default: ../multiview-data when present
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-name|--python)
      [[ $# -ge 2 ]] || { echo "$1 requires a value" >&2; exit 2; }
      case "$1" in --env-name) ENV_NAME="$2" ;; --python) PYTHON_VERSION="$2" ;; esac
      shift 2 ;;
    --no-torch) INSTALL_TORCH=0; shift ;;
    --no-mamma-checkout) shift ;;  # Accepted for older callers; MAMMA is set up separately.
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v conda >/dev/null 2>&1 || { echo "conda was not found on PATH. Install Miniconda/Mambaforge first." >&2; exit 1; }
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda env already exists: $ENV_NAME"
else
  echo "Creating conda env: $ENV_NAME (python=$PYTHON_VERSION)"
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION" pip
fi
run() { conda run --no-capture-output -n "$ENV_NAME" "$@"; }
# Versions of the environment that processed the dataset; see write_constraints.py.
CONSTRAINTS=(-c "$REPO_ROOT/scripts/setup/constraints/converter.txt")
run python -m pip install "${CONSTRAINTS[@]}" pip

if [[ "$INSTALL_TORCH" == "1" ]]; then
  # The PyTorch index carries few versions of torch's dependencies; constrain them only on PyPI.
  if [[ -n "$TORCH_INDEX_URL" ]]; then
    run python -m pip install --index-url "$TORCH_INDEX_URL" "torch==$TORCH_VERSION"
  else
    run python -m pip install "${CONSTRAINTS[@]}" "torch==$TORCH_VERSION"
  fi
  run python -m pip install "${CONSTRAINTS[@]}" scipy smplx
  run python -c 'import torch, scipy, smplx; print("Body-parameter dependency imports passed")'
fi

# The package's own dependencies come from pyproject.toml.
DATA_REPO="${MULTIVIEW_DATA_CHECKOUT:-$REPO_ROOT/../multiview-data}"
packages=(-e "$REPO_ROOT[native]")
if [[ -f "$DATA_REPO/pyproject.toml" ]]; then
  packages+=(-e "$DATA_REPO[native]")
elif [[ -n "${MULTIVIEW_DATA_CHECKOUT:-}" ]]; then
  echo "Invalid MULTIVIEW_DATA_CHECKOUT: $DATA_REPO" >&2
  exit 1
else
  echo "Multiview Data is not on PyPI and no checkout was found at $DATA_REPO." >&2
  echo "Install through publication/vci-suite/install.sh, or set MULTIVIEW_DATA_CHECKOUT." >&2
  exit 1
fi
run python -m pip install "${CONSTRAINTS[@]}" "${packages[@]}"
# Imports most of the converter; many imports are lazy, so also compile the package.
run python process_dataset.py --help >/dev/null
run python -m compileall -q capture_processing process_dataset.py

cat <<EOF

Done.

Run converter:
  ./run.sh capture-process <input_parent> <output_parent>

EOF
