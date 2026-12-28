#!/usr/bin/env bash
# Runs python/live_demo.py on market data. Arguments are forwarded.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/common.sh
source scripts/common.sh

build_extension
python3 -m pip install -q -r python/requirements.txt
python3 python/live_demo.py "$@"
