#!/usr/bin/env bash
# WiLoR hand reconstruction (optional stage, --wilor-hands): isolated conda
# environment, pinned WiLoR checkout and weights. Never updates the other envs.
#
# WiLoR (https://github.com/rolpotamias/WiLoR) is CC BY-NC-ND 4.0 and needs the
# MANO hand model (non-commercial license, account required); download MANO
# first with scripts/setup/download_mano.sh.
#
# Usage: setup_wilor_env.sh [--env-name wilor] [--repo DIR] [--mano-dir DIR] [--check]
#   --repo defaults to $VCI_WILOR_REPO or external/WiLoR,
#   --mano-dir to $VCI_MANO_DIR or models/mano.
set -euo pipefail
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"
env_name="${VCI_WILOR_ENV:-wilor}"
wilor_repo="${VCI_WILOR_REPO:-$repo_root/external/WiLoR}"
mano_dir="${VCI_MANO_DIR:-$repo_root/models/mano}"
check_only=0
while (($#)); do
  case "$1" in
    --env-name|--repo|--mano-dir)
      [[ $# -ge 2 && -n "$2" && "$2" != --* ]] || { echo "Missing value for $1" >&2; exit 2; }
      case "$1" in --env-name) env_name="$2" ;; --repo) wilor_repo="$2" ;; --mano-dir) mano_dir="$2" ;; esac
      shift 2 ;;
    --check) check_only=1; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
# Versions of the environment that processed the dataset; see write_constraints.py.
constraints=(-c "$repo_root/scripts/setup/constraints/wilor.txt")
command -v conda >/dev/null || { echo 'Conda is required for the isolated WiLoR environment.' >&2; exit 1; }
# Pinned commit, weights and hashes live in one place.
read -r repository commit checkpoint checkpoint_sha < <(PYTHONPATH="$repo_root" python3 -c '
from capture_processing.utils import wilor_hands as w
print(w.REPOSITORY, w.COMMIT, w.CHECKPOINT, w.HASHES[w.CHECKPOINT])')
checkpoint_url="https://huggingface.co/spaces/rolpotamias/WiLoR/resolve/main/$checkpoint"
imports='import torch, torchvision, pytorch_lightning, smplx, chumpy, timm, einops, yacs, skimage, cv2, numpy, trimesh, rich; assert torch.__version__.split("+")[0] == "2.7.1"'

if ((!check_only)); then
  if ! conda run -n "$env_name" python -c 'import sys; assert sys.version_info[:2] == (3, 10)' >/dev/null 2>&1; then
    conda create -y -n "$env_name" python=3.10 pip
  fi
  if ! conda run -n "$env_name" python -c "$imports" >/dev/null 2>&1; then
    conda run --no-capture-output -n "$env_name" python -m pip install torch==2.7.1 torchvision==0.22.1 \
      --index-url "${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
    conda run --no-capture-output -n "$env_name" python -m pip install "${constraints[@]}" 'numpy<1.24' opencv-python-headless==4.10.0.84 \
      pytorch-lightning==2.4.0 smplx==0.1.28 timm==1.0.11 yacs==0.1.8 einops==0.8.2 scikit-image==0.24.0 \
      pyrender==0.1.45 trimesh==5.2.5 rich==15.0.0 safetensors setuptools wheel
    # MANO's pickle stores chumpy arrays; chumpy's setup imports pip, so no build isolation.
    conda run --no-capture-output -n "$env_name" python -m pip install "${constraints[@]}" --no-build-isolation \
      'chumpy @ git+https://github.com/mattloper/chumpy@9b045ff5d6588a24a0bab52c83f032e2ba433e17'
  fi
  if [[ ! -d "$wilor_repo/.git" ]]; then
    mkdir -p "$(dirname "$wilor_repo")"
    git clone --quiet "$repository" "$wilor_repo"
  fi
  if [[ "$(git -C "$wilor_repo" rev-parse HEAD)" != "$commit" ]]; then
    git -C "$wilor_repo" fetch --quiet origin "$commit"
    git -C "$wilor_repo" checkout --quiet --detach "$commit"
  fi
  target="$wilor_repo/$checkpoint"
  if [[ ! -s "$target" ]] || [[ "$(sha256sum "$target" | cut -d' ' -f1)" != "$checkpoint_sha" ]]; then
    echo "Downloading the WiLoR weights to $target"
    mkdir -p "$(dirname "$target")"
    curl --fail --location --silent --show-error --output "$target.part" "$checkpoint_url"
    [[ "$(sha256sum "$target.part" | cut -d' ' -f1)" == "$checkpoint_sha" ]] \
      || { rm -f "$target.part"; echo "WiLoR weights failed their checksum: $checkpoint_url" >&2; exit 1; }
    mv "$target.part" "$target"
  fi
fi
conda run --no-capture-output -n "$env_name" python -c "$imports; print('WiLoR runtime imports passed')"
PYTHONPATH="$repo_root" python3 -c '
import sys
from capture_processing.utils.wilor_hands import WilorOptions, verify_assets
print("Verified WiLoR checkout, weights and MANO:", verify_assets(WilorOptions(repo=sys.argv[1], mano_dir=sys.argv[2])))
' "$wilor_repo" "$mano_dir"
