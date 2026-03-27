#!/bin/bash
# Usage: script/loop.sh house-prices-advanced-regression-techniques 5
#   Pulls once, then runs proposer + runner N times (default 10).
set -e

SLUG="${1:?Usage: script/loop.sh <slug> [repetitions]}"
COUNT="${2:-10}"

git pull

for i in $(seq 1 "$COUNT"); do
  echo "=== Run $i/$COUNT ==="
  ruby script/proposer.rb "$SLUG" && ruby script/runner.rb
done
