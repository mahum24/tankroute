#!/usr/bin/env bash
# Everything, from an empty checkout to the figures and the README.
set -euo pipefail
cd "$(dirname "$0")/.."

python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -e ".[dev]"

.venv/bin/tankroute fetch
.venv/bin/python -m pytest tests -q
.venv/bin/tankroute run
.venv/bin/python scripts/make_charts.py
.venv/bin/python scripts/make_readme.py
