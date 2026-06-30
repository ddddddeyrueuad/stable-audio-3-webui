#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$SCRIPT_DIR/.venv"

if [ ! -f "$VENV_DIR/bin/activate" ]; then
    echo "[ERROR] Virtual environment not found at $VENV_DIR"
    echo "        Please run ./setup.sh first."
    exit 1
fi

source "$VENV_DIR/bin/activate"

HOST="127.0.0.1"
PORT="7860"
SHARE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --share) SHARE="--share"; shift ;;
        --port) PORT="$2"; shift 2 ;;
        --host) HOST="$2"; shift 2 ;;
        --lan) HOST="0.0.0.0"; shift ;;
        *) shift ;;
    esac
done

echo ""
echo "╔═════════════════════════════════════════════════╗"
echo "║     Stable Audio 3 - WebUI                     ║"
echo "╚═════════════════════════════════════════════════╝"
echo ""
echo "  Starting WebUI..."
echo "  Open http://${HOST}:${PORT} in your browser"
echo "  Press Ctrl+C to stop"
echo ""

python webui.py --host "$HOST" --port "$PORT" $SHARE
