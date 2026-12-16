#!/usr/bin/env bash
# Leave-running driver for a Linux server. Downloads the TotalSegmentator dataset (CC BY 4.0, ~23.6 GB, CT plus masks, so no GPU is needed for it),
# lists the scans, and runs scripts/batch_phantom.py on a random sample. Safe to stop and start again: downloads resume and finished scans are skipped.
#
#   nohup bash scripts/server_run.sh /data/ct2code 100 > /data/ct2code/driver.log 2>&1 &
#   tail -f /data/ct2code/runs/ts_100/runner.log
#
# Arguments: DATA_DIR (needs ~60 GB free), N (number of scans, default 100; 0 = all). Environment: WORKERS (default 6), SEED (default 1).
set -euo pipefail
DATA="${1:?usage: server_run.sh DATA_DIR [N]}"; N="${2:-100}"; WORKERS="${WORKERS:-6}"; SEED="${SEED:-1}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; mkdir -p "$DATA"; cd "$DATA"
ZIP=Totalsegmentator_dataset_v201.zip; URL="https://zenodo.org/api/records/10047292/files/$ZIP/content"; MD5=fe250e5718e0a3b5df4c4ea9d58a62fe
if [ ! -f ts_dataset.extracted ]; then
  echo "$(date) downloading $ZIP"; curl -L -C - --retry 20 --retry-delay 30 --retry-all-errors -o "$ZIP" "$URL"
  echo "$(date) checking md5"; echo "$MD5  $ZIP" | md5sum -c -
  echo "$(date) unzipping"; mkdir -p ts_dataset && unzip -q -o "$ZIP" -d ts_dataset && touch ts_dataset.extracted && rm -f "$ZIP"
fi
[ -f scans.csv ] || python "$HERE/batch_phantom.py" --discover ts_dataset --manifest scans.csv
LIMIT=(); [ "$N" -gt 0 ] && LIMIT=(--limit "$N" --shuffle "$SEED")
NAME="ts_${N}"
echo "$(date) starting batch: $N scans, $WORKERS workers"
python "$HERE/batch_phantom.py" --manifest scans.csv --out "runs/$NAME" --workers "$WORKERS" --threads 2 --bone-workers 2 "${LIMIT[@]}"
echo "$(date) finished; see runs/$NAME/summary.csv"
