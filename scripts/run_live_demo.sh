#!/usr/bin/env bash
# Builds the pybind11 extension if needed, ensures yfinance/pandas/numpy are
# installed, and runs python/live_demo.py, which estimates spot, volatility,
# correlation, and the risk-free rate from real market data instead of
# hardcoded values. Any arguments are forwarded to live_demo.py, so you can
# do things like:
#   ./scripts/run_live_demo.sh --tickers AAPL MSFT NVDA --lookback 1y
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

python3 -c "import yfinance, pandas, numpy" 2>/dev/null || {
    echo "Installing yfinance, pandas, and numpy..."
    pip install yfinance pandas numpy --break-system-packages
}

echo ""
cd python && python3 live_demo.py "$@"
