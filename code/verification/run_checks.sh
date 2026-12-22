#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python diagonal.py > diagonal.log
python verify.py > verification.txt
python scaling.py > scaling.txt
cat verification.txt scaling.txt
