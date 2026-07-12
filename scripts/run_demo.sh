#!/usr/bin/env bash
# Builds AADXVA if needed and runs the C++ demo application (aadxva_demo),
# the end-to-end report across scenario generation, pricing, exposure,
# XVA, adjoint sensitivities, MVA, and wrong-way risk.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -x build/aadxva_demo ]]; then
    echo "aadxva_demo not found, configuring and building first..."
    mkdir -p build
    (cd build && cmake .. -DCMAKE_BUILD_TYPE=Release && make -j"$(nproc)")
else
    echo "Using existing build at build/aadxva_demo (run scripts/build.sh for a clean rebuild)"
fi

echo ""
./build/aadxva_demo
