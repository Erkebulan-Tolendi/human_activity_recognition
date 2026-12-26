#!/bin/sh
# Starts the HUMAN AI website. Options: --share (same Wi-Fi), --public (behind https), --port N, --no-browser
cd "$(dirname "$0")" || exit 1
PY=.venv/bin/python

fail() { printf '\n  ERROR: %s\n\n' "$1"; exit 1; }

# 1. Python environment, created on the first start only
if ! "$PY" -c "" 2>/dev/null; then
  BASE=""
  for c in python3.14 python3.13 python3.12 python3.11 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then BASE=$c; break; fi
  done
  [ -n "$BASE" ] || fail "Python 3.11 or newer was not found. Install it from https://www.python.org/downloads/ and start again."
  echo "  First start: creating the Python environment ..."
  "$BASE" -m venv --clear .venv || fail "The Python environment could not be created."
fi

# 2. Packages, installed again only when a requirements file has changed
WANT=$(cat requirements.txt webapp/requirements.txt | cksum)
if [ "$(cat .venv/.har_packages 2>/dev/null)" != "$WANT" ]; then
  echo "  Checking Python packages (the first time this takes a few minutes) ..."
  "$PY" -m pip install -q --disable-pip-version-check -r requirements.txt -r webapp/requirements.txt ||
    fail "Packages could not be installed. Check the internet connection and start again."
  echo "$WANT" > .venv/.har_packages
fi

# 3. Trained model
ls experiments/checkpoints/*.pt >/dev/null 2>&1 || fail "No trained model in experiments/checkpoints. On the original computer run '.venv/bin/python webapp/make_package.py' and use the package it creates."
[ -f data/processed/metadata.csv ] && [ -f data/processed/flow_features.csv ] ||
  fail "data/processed is incomplete. On the original computer run '.venv/bin/python webapp/make_package.py' and use the package it creates."

# 4. Website, already built; built again only if it is missing
if [ ! -f webapp/frontend/dist/index.html ]; then
  command -v npm >/dev/null 2>&1 || fail "The built website is missing and Node.js was not found. Install it from https://nodejs.org or copy webapp/frontend/dist."
  echo "  Building the website ..."
  (cd webapp/frontend && npm ci --silent && npm run build --silent) || fail "The website could not be built."
fi

exec "$PY" webapp/launch.py "$@"
