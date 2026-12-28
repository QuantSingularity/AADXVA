#!/usr/bin/env bash
# Builds and runs the C++ demo report.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/common.sh
source scripts/common.sh

build_cpp
./build/aadxva_demo
