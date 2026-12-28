#!/usr/bin/env bash
# Runs python/demo.py against a freshly built extension.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/common.sh
source scripts/common.sh

build_extension
require_python_packages numpy
python3 python/demo.py
