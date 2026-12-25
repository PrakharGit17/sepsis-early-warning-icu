#!/bin/bash
# One-shot: (optional synthetic data) -> train -> report -> dashboard.   Usage: bash run_all.sh
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt
if [ ! -d data/training_setA ]; then python3 src/make_synthetic_data.py; fi
python3 src/train.py
python3 src/make_report.py
streamlit run app.py
