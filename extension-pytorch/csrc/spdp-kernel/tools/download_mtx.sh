#!/usr/bin/env bash
# Download SuiteSparse MatrixMarket files listed in a manifest.
# manifest lines: <Name> or <Group>/<Name>
# Usage: ./download_mtx.sh [manifest_path] [output_dir]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPDP_KERNEL_HOME="${SPDP_KERNEL_HOME:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
INDEX_URL="https://sparse.tamu.edu/?per_page=All"

manifest="${1:-${SPDP_KERNEL_HOME}/tools/manifest.list}"
outdir="${2:-${SPDP_KERNEL_HOME}/mtx}"

if [ ! -f "$manifest" ]; then
  echo "[error] manifest not found: $manifest" >&2
  exit 1
fi
mkdir -p "$outdir"

TMP_INDEX_MAP=""
trap 'rm -f "$TMP_INDEX_MAP"' EXIT

needs_name_resolution=0
while IFS= read -r line; do
  item=$(echo "$line" | tr -d '[:space:]')
  [ -z "$item" ] && continue
  if [[ "$item" != */* ]]; then
    needs_name_resolution=1
    break
  fi
done < "$manifest"

if [ "$needs_name_resolution" -eq 1 ]; then
  TMP_INDEX_MAP="$(mktemp)"
  echo "[info] resolving <Name> entries using SuiteSparse index"
  if ! curl -fsSL "$INDEX_URL" \
    | grep -oE 'href="/[^/]+/[^/]+"' \
    | sed 's/^href="\///; s/"$//' \
    | awk -F'/' '!seen[$NF]++ { print $NF "\t" $0 }' > "$TMP_INDEX_MAP"; then
    echo "[error] failed to fetch SuiteSparse index; use <Group>/<Name> entries in manifest" >&2
    exit 1
  fi
fi

download() {
  local url="$1"
  local dest="$2"
  if command -v wget >/dev/null 2>&1; then
    wget -q -O "$dest" "$url"
  else
    curl -fL -o "$dest" "$url"
  fi
}

while read -r line; do
  name=$(echo "$line" | tr -d '[:space:]')
  [ -z "$name" ] && continue

  if [[ "$name" != */* ]]; then
    if [ -z "$TMP_INDEX_MAP" ]; then
      echo "[fail] cannot resolve $name (index map unavailable)"
      continue
    fi
    resolved=$(awk -F'\t' -v target="$name" '$1==target { print $2; exit }' "$TMP_INDEX_MAP")
    if [ -z "$resolved" ]; then
      echo "[fail] cannot resolve matrix name in index: $name"
      continue
    fi
    name="$resolved"
  fi

  base="$(basename "${name}")"
  dest="${outdir}/${base}.mtx"
  if [ -f "$dest" ]; then
    echo "[skip] $dest exists"
    continue
  fi

  tar_url="https://sparse.tamu.edu/MM/${name}.tar.gz"
  tmpdir=$(mktemp -d)
  echo "[get] $tar_url"
  if download "$tar_url" "${tmpdir}/${base}.tar.gz"; then
    if tar -xzf "${tmpdir}/${base}.tar.gz" -C "$tmpdir"; then
      mtx_found=$(find "$tmpdir" -name "*.mtx" | head -n 1)
      if [ -n "$mtx_found" ]; then
        mv "$mtx_found" "$dest"
        echo "[ok] extracted to $dest"
        rm -rf "$tmpdir"
        continue
      fi
    fi
    echo "[warn] tarball download/extract failed, fallback to .mtx"
  fi
  rm -rf "$tmpdir"

  url="https://sparse.tamu.edu/MM/${name}.mtx"
  echo "[get] $url"
  if ! download "$url" "$dest"; then
    echo "[fail] could not fetch $name"
    continue
  fi
done < "$manifest"

echo "[done] files in $outdir"
