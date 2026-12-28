#!/usr/bin/env bash
# Builds and runs the test suite. Arguments are forwarded to ctest.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/common.sh
source scripts/common.sh

build_cpp
cd build
ctest --output-on-failure "$@"
