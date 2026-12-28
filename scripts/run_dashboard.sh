#!/usr/bin/env bash
# Launches the Streamlit dashboard. Arguments go to "streamlit run".
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck source=scripts/common.sh
source scripts/common.sh

build_extension
python3 -m pip install -q -r python/requirements.txt
python3 -m streamlit run python/streamlit_app.py "$@"
