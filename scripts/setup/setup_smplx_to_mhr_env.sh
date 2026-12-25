#!/usr/bin/env bash
# Install the official conversion runtime, preserving existing checkouts.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MHR_REPO="${MHR_REPO:-$REPO_ROOT/external/MHR}"
MHR_COMMIT="${MHR_COMMIT:-d96fafa33bbf018647c70c3525e91f53e79d2a14}"
if [[ ! -e "$MHR_REPO" ]]; then
  git clone --no-checkout https://github.com/facebookresearch/MHR.git "$MHR_REPO"
  git -C "$MHR_REPO" checkout --detach "$MHR_COMMIT"
fi
if [[ -e "$MHR_REPO/.git" ]]; then
  git -C "$MHR_REPO" submodule update --init --recursive
fi
if command -v pixi >/dev/null 2>&1; then
  PIXI_COMMAND=(pixi)
else
  PIXI_COMMAND=(conda run --no-capture-output -n vci-pixi pixi)
fi
# The conversion also needs smplx, scikit-learn, tqdm, Pillow, OpenCV and Rerun.
# Install them from the manifest and lock of the machines that processed the
# dataset rather than re-solving, which would pick whatever versions are current.
# pixi.lock is part of the MHR stage signature.
if [[ "$(git -C "$MHR_REPO" rev-parse HEAD 2>/dev/null)" != "$MHR_COMMIT" ]]; then
  echo "Warning: $MHR_REPO is not at the pinned MHR commit $MHR_COMMIT; the lock may not fit it." >&2
fi
for file in pyproject.toml pixi.lock; do
  if ! cmp -s "$REPO_ROOT/scripts/setup/mhr/$file" "$MHR_REPO/$file"; then
    echo "Installing the pinned MHR $file"
    cp "$REPO_ROOT/scripts/setup/mhr/$file" "$MHR_REPO/$file"
  fi
done
cd "$MHR_REPO"
"${PIXI_COMMAND[@]}" install --frozen
if [[ ! -f assets/lod1.fbx ]]; then
  "${PIXI_COMMAND[@]}" run python -m mhr.download_assets --release v1.0.1 --dest .
fi
printf '\nOfficial SMPL-X → MHR runtime ready: %s\n' "$MHR_REPO/.pixi/envs/default/bin/python"
