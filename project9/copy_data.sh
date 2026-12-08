#!/usr/bin/env bash
# Copy info.txt and radeval.csv from each adoptors/<date_time_folder>/ into
# outcome/data/<date_time_folder>/. Missing files are replaced with a
# no-<file_name> placeholder file.
set -euo pipefail

cd "$(dirname "$0")"

SRC_DIR="adoptors"
DEST_ROOT="outcome/data"

for src in "$SRC_DIR"/*/; do
    [ -d "$src" ] || continue
    folder="$(basename "$src")"
    dest="$DEST_ROOT/$folder"
    mkdir -p "$dest"

    for f in info.txt radeval.csv; do
        if [ -f "$src$f" ]; then
            cp "$src$f" "$dest/$f"
        else
            touch "$dest/no-$f"
        fi
    done
done

echo "Done. Copied data into $DEST_ROOT/"