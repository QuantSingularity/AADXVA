#!/usr/bin/env bash
# Builds the C++ targets. Pass --python to build the bindings too.
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/common.sh
source scripts/common.sh

if [[ "${1:-}" == "--python" ]]; then
    build_extension
else
    build_cpp
fi
