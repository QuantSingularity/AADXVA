#!/usr/bin/env bash
# Builds AADXVA if there is no existing build, then runs the full C++ test
# suite through ctest. Any arguments are forwarded to ctest, so you can do
# things like:
#   ./scripts/test.sh -R AdjointSensitivities
#   ./scripts/test.sh --verbose
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -f build/Makefile ]]; then
    echo "No existing build found in ./build, configuring and building first..."
    mkdir -p build
    (cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)")
else
    echo "Using existing build in ./build (run scripts/build.sh for a clean rebuild)"
    (cd build && make -j"$(nproc)")
fi

echo ""
echo "Running test suite..."
cd build
ctest --output-on-failure "$@"
