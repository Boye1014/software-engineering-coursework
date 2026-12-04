#!/usr/bin/env bash
# 目标检测系统启动脚本（macOS / Linux）
set -e
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
command -v "$PY" >/dev/null 2>&1 || {
  echo "[ERROR] python3 not found. Install Python 3.10+ first."
  exit 1
}

if [ ! -d .venv ]; then
  echo "[1/3] Creating virtual environment .venv ..."
  "$PY" -m venv .venv
fi

if ! .venv/bin/python -c "import flask, ultralytics" >/dev/null 2>&1; then
  echo "[2/3] Installing dependencies, first run takes several minutes ..."
  .venv/bin/python -m pip install --upgrade pip >/dev/null
  .venv/bin/python -m pip install -r requirements.txt
else
  echo "[2/3] Dependencies already installed."
fi

echo "[3/3] Starting http://127.0.0.1:5000  (press Ctrl+C to stop)"
(
  sleep 3
  xdg-open http://127.0.0.1:5000 >/dev/null 2>&1 || open http://127.0.0.1:5000 >/dev/null 2>&1 || true
) &
exec .venv/bin/python app.py
