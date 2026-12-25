#!/usr/bin/env bash
# Clone LiveMCPBench (server configs, tasks, annotated files) into third_party/.
set -euo pipefail
cd "$(dirname "$0")/.."

DEST=third_party/LiveMCPBench
if [ -d "$DEST/.git" ]; then
  git -C "$DEST" pull --ff-only
else
  mkdir -p third_party
  git clone --depth 1 https://github.com/icip-cas/LiveMCPBench.git "$DEST"
fi

echo "Server config: $DEST/tools/LiveMCPTool/all_config.json"
echo "Tasks:         $DEST/annotated_data/all_annotations.json"
