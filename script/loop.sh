#!/bin/bash
# Usage: script/loop.sh [repetitions]
#   Shows a menu of competitions, then runs proposer + runner N times (default 1).
set -e

SLUGS=(
  "house-prices-advanced-regression-techniques"
  "march-machine-learning-mania-2026"
  "playground-series-s6e3"
)
NAMES=(
  "House Prices"
  "March Machine Learning Mania 2026"
  "Predict Customer Churn"
)

echo "Select a competition:"
for i in "${!SLUGS[@]}"; do
  echo "  $((i+1))) ${NAMES[$i]}"
done

read -rp "Enter choice [1-${#SLUGS[@]}]: " choice

if [[ ! "$choice" =~ ^[0-9]+$ ]] || (( choice < 1 || choice > ${#SLUGS[@]} )); then
  echo "Invalid choice." >&2
  exit 1
fi

SLUG="${SLUGS[$((choice-1))]}"
COUNT="${1:-1}"

echo "Running $SLUG ($COUNT iteration(s))..."

for i in $(seq 1 "$COUNT"); do
  echo "=== Run $i/$COUNT ==="
  git pull
  ruby script/proposer.rb "$SLUG" && ruby script/runner.rb
done
