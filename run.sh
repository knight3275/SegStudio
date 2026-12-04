#!/usr/bin/env bash
# 一键启动（Linux / macOS）：使用已安装的 .venv，不再自动同步依赖。
set -e
cd "$(dirname "$0")"

if [ ! -x .venv/bin/python ]; then
  echo ".venv not found. Run ./install.sh cuda (GPU) or ./install.sh cpu first." >&2
  exit 1
fi

exec .venv/bin/python app.py "$@" --open
