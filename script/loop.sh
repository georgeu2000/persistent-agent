#!/bin/bash
set -e

SLUG="playground-series-s6e3"
COUNT="${1:-10}"

for i in $(seq 1 "$COUNT"); do
  echo "=== Run $i/$COUNT ==="
  ruby script/proposer.rb "$SLUG" && ruby script/runner.rb
done
