#!/usr/bin/env bash
# IE415 VI-SLAM Studio (macOS / Linux).  Usage: ./run_app.sh [--https]
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
source .venv/bin/activate
pip install -q -r requirements.txt
python webapp/server.py "$@"
