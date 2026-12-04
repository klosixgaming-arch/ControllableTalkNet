#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x ".venv/bin/python" ]; then
  echo "Virtual environment not found. Running ./setup.sh first..."
  ./setup.sh
fi
exec .venv/bin/python controllable_talknet.py "$@"
