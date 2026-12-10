#!/bin/sh
set -eu

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
repo_root=$(CDPATH= cd -- "$script_dir/../.." && pwd)
manifest="$script_dir/checkpoint-manifest.json"
asset_dir=${INFEN_ASSET_DIR:-"$repo_root/checkpoints"}
verify_only=

usage() {
    printf '%s\n' "usage: $0 [--asset-dir DIR] [--verify-only DIR]"
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --asset-dir)
            [ "$#" -ge 2 ] || { usage >&2; exit 2; }
            asset_dir=$2
            shift 2
            ;;
        --verify-only)
            [ "$#" -ge 2 ] || { usage >&2; exit 2; }
            verify_only=$2
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage >&2
            exit 2
            ;;
    esac
done

if [ -n "$verify_only" ]; then
    exec python3 "$script_dir/verify_checkpoint.py" --manifest "$manifest" "$verify_only"
fi

revision=$(jq -er '.model.revision' "$manifest")
base_url=$(jq -er '.model.base_url' "$manifest")
destination="$asset_dir/Qwen3-0.6B/$revision"

if [ -e "$destination" ]; then
    python3 "$script_dir/verify_checkpoint.py" --manifest "$manifest" "$destination"
    printf 'checkpoint already present: %s\n' "$destination"
    exit 0
fi

mkdir -p "$asset_dir/Qwen3-0.6B"
staging=$(mktemp -d "$asset_dir/Qwen3-0.6B/.download-$revision.XXXXXX")
cleanup() {
    rm -rf -- "$staging"
}
trap cleanup EXIT HUP INT TERM

jq -r '.files[].path' "$manifest" | while IFS= read -r relative_path; do
    case "$relative_path" in
        ''|/*|*..*)
            printf 'unsafe manifest path: %s\n' "$relative_path" >&2
            exit 1
            ;;
    esac
    printf 'downloading %s\n' "$relative_path"
    curl --proto '=https' --tlsv1.2 --fail --show-error --location --retry 3 \
        --output "$staging/$relative_path.part" "$base_url/$relative_path?download=true"
    mv -- "$staging/$relative_path.part" "$staging/$relative_path"
done

python3 "$script_dir/verify_checkpoint.py" --manifest "$manifest" "$staging"
mv -- "$staging" "$destination"
trap - EXIT HUP INT TERM
printf 'checkpoint ready: %s\n' "$destination"
