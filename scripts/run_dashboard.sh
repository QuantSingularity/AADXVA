#!/usr/bin/env bash
# Builds the pybind11 extension if needed, ensures streamlit/plotly/pandas/
# numpy/yfinance are installed, and launches the interactive dashboard at
# python/streamlit_app.py. Any arguments are forwarded to `streamlit run`,
# so you can do things like:
#   ./scripts/run_dashboard.sh --server.port 8502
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

python3 -c "import streamlit, plotly, yfinance, pandas, numpy" 2>/dev/null || {
    echo "Installing streamlit, plotly, yfinance, pandas, and numpy..."
    pip install streamlit plotly yfinance pandas numpy --break-system-packages
}

echo ""
streamlit run python/streamlit_app.py "$@"
