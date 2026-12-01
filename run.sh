#!/usr/bin/env bash
# 一键启动（Linux / macOS）并自动打开浏览器。首次运行前: pip install -r requirements.txt
set -e
cd "$(dirname "$0")"
exec python3 app.py "$@" --open
