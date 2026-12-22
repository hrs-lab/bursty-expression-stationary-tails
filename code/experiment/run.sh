#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python reconstruct.py
python analyze.py | tee report.txt
python bounds.py | tee bounds.txt
python check_identity.py | tee identity.txt
python check_summary.py | tee offline.txt
