#!/usr/bin/env bash
# Download the MANO hand model (mano_v1_2.zip) from the MPI download server.
#
# Requires a MANO account (https://mano.is.tue.mpg.de/register.php) and
# acceptance of the MANO license. Credentials are read from files so they never
# appear on the command line or in the process list.
#
# Usage: download_mano.sh USERNAME_FILE PASSWORD_FILE [TARGET_DIR]
#   TARGET_DIR defaults to $VCI_MANO_DIR or models/mano.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  sed -n '2,9p' "$0" >&2
  exit 2
fi
user_file="$1"
password_file="$2"
repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
target="${3:-${VCI_MANO_DIR:-$repo_root/models/mano}}"
mkdir -p "$target"
target="$(cd "$target" && pwd)"
archive="$target/mano_v1_2.zip"

if [[ ! -s "$archive" ]] || ! unzip -tq "$archive" >/dev/null 2>&1; then
  echo "Downloading mano_v1_2.zip to $target"
  # Sign in through the site's login form (session cookie), then fetch the file
  # from the downloads page. --data-urlencode NAME@FILE sends a file's content;
  # line breaks are stripped first since they would become part of the value.
  secrets="$(mktemp -d)"
  trap 'rm -rf "$secrets"' EXIT
  tr -d '\r\n' < "$user_file" > "$secrets/username"
  tr -d '\r\n' < "$password_file" > "$secrets/password"
  curl --location --silent --show-error --cookie-jar "$secrets/cookies" --output "$secrets/login.html" \
    --data-urlencode "username@$secrets/username" --data-urlencode "password@$secrets/password" \
    https://mano.is.tue.mpg.de/login.php
  if ! grep -q 'div_logout' "$secrets/login.html"; then
    echo "MANO sign-in failed: check username and password (and that the account is activated)." >&2
    exit 1
  fi
  status="$(curl --location --silent --show-error --cookie "$secrets/cookies" --output "$archive.part" \
    --write-out '%{http_code}' 'https://mano.is.tue.mpg.de/download/dl.php?domain=mano&resume=1&sfile=mano_v1_2.zip')"
  rm -rf "$secrets"
  if ! unzip -tq "$archive.part" >/dev/null 2>&1; then
    rm -f "$archive.part"
    echo "Download failed (HTTP $status): the server did not return the archive; accept the MANO license on the website." >&2
    exit 1
  fi
  mv "$archive.part" "$archive"
fi

unzip -oq "$archive" -d "$target"
found=0
for name in MANO_RIGHT.pkl MANO_LEFT.pkl; do
  path="$(find "$target" -name "$name" -print -quit)"
  if [[ -z "$path" ]]; then
    echo "Missing $name in $archive" >&2
    exit 1
  fi
  ln -sfn "$path" "$target/$name"
  found=$((found + 1))
done
(cd "$target" && sha256sum mano_v1_2.zip "$(readlink MANO_RIGHT.pkl)" "$(readlink MANO_LEFT.pkl)")
echo "MANO model ready: $target/MANO_RIGHT.pkl, $target/MANO_LEFT.pkl"
