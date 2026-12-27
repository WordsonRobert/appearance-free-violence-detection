#!/usr/bin/env bash
# Backup to the user's private Google Drive (COMPUTE_AND_PERSISTENCE §2). copy-only: never deletes on Drive.
# Skips in-progress cache dirs (*.tmp-*). The age key (~/.config/gatv/age.key) is NEVER uploaded.
set -uo pipefail
cd "$(dirname "$0")/.."
REMOTE=$(python3 -c "import yaml;c=yaml.safe_load(open('configs/drive.yaml'));print(c['remote']+c['root'])")
rc=0
for d in ledger manifests sealed runs caches; do
  [ -d "$d" ] || continue
  t0=$(date +%s)
  rclone copy "$d" "$REMOTE/$d" --exclude "*.tmp-*/**" --exclude "*.tmp" --exclude "*.age.key" \
    --transfers 4 --checkers 8 --stats-one-line --stats 60s -v 2>&1 | grep -E "ERROR|Transferred:" | tail -2 || true
  # verify only files that existed when this copy started (jobs keep writing runs/caches during a sync)
  rclone check "$d" "$REMOTE/$d" --one-way --size-only --min-age "$(( $(date +%s) - t0 ))s" \
    --exclude "*.tmp-*/**" --exclude "*.tmp" -q || { echo "CHECK FAILED $d"; rc=1; }
done
echo "DRIVE_SYNC_END rc=$rc $(date -Iseconds)"
exit $rc
