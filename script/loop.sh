#!/bin/bash
# Usage: script/loop.sh house-prices-advanced-regression-techniques 5
#   Pulls before each run, then runs proposer + runner N times (default 1).
set -e

SLUG="${1:?Usage: script/loop.sh <slug> [repetitions]}"
COUNT="${2:-1}"

for i in $(seq 1 "$COUNT"); do
  echo "=== Run $i/$COUNT ==="
  git pull
  ruby script/proposer.rb "$SLUG" && ruby script/runner.rb
done
