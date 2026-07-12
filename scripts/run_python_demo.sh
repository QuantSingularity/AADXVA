#!/usr/bin/env bash
# Builds the pybind11 extension if needed and runs python/demo.py, which
# drives the engine with the same hand-picked market data as the C++ demo.
# Useful as a first check that the Python bindings built correctly.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! python3 -c "import sys; sys.path.insert(0, 'python'); import aadxva_py" 2>/dev/null; then
    echo "aadxva_py extension not importable, building it now..."
    python3 -c "import pybind11" 2>/dev/null || pip install pybind11 --break-system-packages
    PYBIND_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
    mkdir -p build
    (cd build && cmake .. -DCMAKE_BUILD_TYPE=Release \
        -DAADXVA_BUILD_PYTHON=ON -Dpybind11_DIR="${PYBIND_DIR}" && \
        make aadxva_py -j"$(nproc)")
    cp build/aadxva_py*.so python/
    echo "Copied Python extension to python/"
else
    echo "aadxva_py extension already importable, skipping build"
fi

echo ""
cd python && python3 demo.py
