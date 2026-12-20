#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
START=contour EDGE_MODE=warped exec bash train_edge_mind.sh "$@"
