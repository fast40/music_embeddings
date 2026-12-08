#!/usr/bin/env bash
set -euo pipefail

BASE_URL="https://storage.googleapis.com/download.magenta.tensorflow.org/datasets/nsynth"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
if [[ "$(pwd -P)" != "$REPO_ROOT" ]]; then
  echo "run this from the repo root: $REPO_ROOT" >&2
  exit 2
fi
SUMS_FILE="$SCRIPT_DIR/nsynth.sha256"
DEST="data"
EXTRACT=1
SPLITS=()
split_set=0

usage() {
  cat <<'EOF'
Usage: download_nsynth.sh [options]

Options:
  -s, --split SPLIT    test, valid, train, or all (default: all, repeatable)
      --dest DIR       download and extract into DIR (default: data)
      --no-extract     keep tarballs packed, do not unpack
  -h, --help           show this help

Sizes (download -> unpacked):
  test   349 MB ->  524 MB
  valid  1.1 GB ->  1.5 GB
  train   24 GB ->   37 GB
EOF
}

while (($#)); do
  case "$1" in
    -s|--split)
      case "${2:-}" in
        test|valid|train|all) ;;
        *) echo "expected --split test, valid, train, or all" >&2; exit 2 ;;
      esac
      if ((split_set == 0)); then SPLITS=(); split_set=1; fi
      SPLITS+=("$2"); shift 2 ;;
    --dest)
      if [[ -z "${2:-}" ]]; then echo "expected a directory after --dest" >&2; exit 2; fi
      DEST="$2"; shift 2 ;;
    --no-extract) EXTRACT=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

if ((split_set == 0)); then
  SPLITS=(test valid train)
elif [[ " ${SPLITS[*]} " == *" all "* ]]; then
  SPLITS=(test valid train)
fi

mkdir -p -- "$DEST"

verify() {
  local file="$1" out="$2" expected actual
  [[ -f "$SUMS_FILE" ]] || return 0
  expected="$(awk -v f="$file" '$2 == f { print $1 }' "$SUMS_FILE")"
  if [[ -z "$expected" ]]; then
    echo "no checksum for $file (add it to $SUMS_FILE)"
    return 0
  fi
  actual="$(sha256sum "$out" | awk '{ print $1 }')"
  if [[ "$actual" != "$expected" ]]; then
    echo "checksum mismatch: $out" >&2
    exit 1
  fi
  echo "verified: $out"
}

extract_dir=
trap 'if [[ -n "$extract_dir" ]]; then rm -rf -- "$extract_dir"; fi' EXIT

for split in "${SPLITS[@]}"; do
  file="nsynth-${split}.jsonwav.tar.gz"
  url="$BASE_URL/$file"
  out="$DEST/$file"
  unpacked="$DEST/nsynth-${split}"

  if ((EXTRACT)) && [[ -f "$unpacked/examples.json" && -d "$unpacked/audio" ]]; then
    echo "unpacked: $unpacked"
    if [[ -f "$out" ]]; then verify "$file" "$out"; fi
    continue
  fi

  if [[ -f "$out" ]]; then
    echo "exists: $out"
  else
    echo "downloading: $url"
    part="$out.part"
    curl -fL --retry 3 --retry-delay 5 -C - -o "$part" "$url"
    gzip -t -- "$part"
    verify "$file" "$part"
    mv -- "$part" "$out"
  fi
  verify "$file" "$out"

  if ((EXTRACT)); then
    if [[ -e "$unpacked" ]]; then
      echo "incomplete split directory: $unpacked; move it aside before retrying" >&2
      exit 1
    fi
    echo "unpacking: $out -> $DEST/"
    extract_dir=$(mktemp -d -- "$DEST/.extract-${split}.XXXXXX")
    tar -xzf "$out" -C "$extract_dir"
    test -f "$extract_dir/nsynth-${split}/examples.json"
    test -d "$extract_dir/nsynth-${split}/audio"
    mv -T -- "$extract_dir/nsynth-${split}" "$unpacked"
    rmdir -- "$extract_dir"
    extract_dir=
    echo "unpacked: $unpacked"
  fi
done
