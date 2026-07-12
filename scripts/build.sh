#!/usr/bin/env bash
# Configures and builds AADXVA in ./build. Pass --python to also build the
# pybind11 module (requires `pip install pybind11` first).
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON_FLAG=""
if [[ "${1:-}" == "--python" ]]; then
    PYBIND_DIR=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())")
    PYTHON_FLAG="-DAADXVA_BUILD_PYTHON=ON -Dpybind11_DIR=${PYBIND_DIR}"
    echo "Building with Python bindings (pybind11_DIR=${PYBIND_DIR})"
fi

mkdir -p build
cd build
# shellcheck disable=SC2086
cmake .. -DCMAKE_BUILD_TYPE=Release ${PYTHON_FLAG}
make -j"$(nproc)"

if [[ "${1:-}" == "--python" ]]; then
    cp aadxva_py*.so ../python/
    echo "Copied Python extension to python/"
fi

echo ""
echo "Build complete. Run tests with:   cd build && ctest --output-on-failure"
echo "Run the demo with:                ./build/aadxva_demo"
