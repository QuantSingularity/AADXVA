#!/usr/bin/env bash
# Shared helpers, sourced by the other scripts. Run from the repository root.

build_cpp() {
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release "$@"
    cmake --build build -j "$(nproc 2>/dev/null || echo 4)"
}

require_python_packages() {
    # Takes importable module names, which match the pip names used here.
    local missing=()
    local module
    for module in "$@"; do
        python3 -c "import ${module}" 2>/dev/null || missing+=("${module}")
    done
    if ((${#missing[@]})); then
        echo "Installing: ${missing[*]}"
        python3 -m pip install "${missing[@]}" || {
            echo "pip install failed. Activate a virtual environment and retry." >&2
            exit 1
        }
    fi
}

# Always runs an incremental build, so the extension never lags behind the source.
build_extension() {
    require_python_packages pybind11
    build_cpp -DAADXVA_BUILD_PYTHON=ON \
        -Dpybind11_DIR="$(python3 -m pybind11 --cmakedir)" \
        -DPython_EXECUTABLE="$(command -v python3)" \
        -DPYBIND11_FINDPYTHON=ON
    rm -f python/aadxva_py*.so
    cp build/aadxva_py*.so python/
}
