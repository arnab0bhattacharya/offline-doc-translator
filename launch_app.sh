#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
APP_BIN="$SCRIPT_DIR/dist/OfflineTranslator/OfflineTranslator"

if [ ! -x "$APP_BIN" ]; then
    echo "[!] Application binary not found at $APP_BIN"
    echo "[*] Please run: python3 build.py"
    exit 1
fi

exec "$APP_BIN" "$@"
