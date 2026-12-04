#!/usr/bin/env bash
# 安装依赖：./install.sh cuda|cpu [realsense]
set -e
cd "$(dirname "$0")"

case "${1:-}" in
  cpu|cuda) EXTRA="$1" ;;
  *)
    echo "Usage: ./install.sh <cpu|cuda> [realsense]" >&2
    echo "  ./install.sh cuda              NVIDIA GPU (CUDA 12.8)" >&2
    echo "  ./install.sh cpu               CPU only" >&2
    echo "  ./install.sh cuda realsense    also install RealSense support" >&2
    exit 2
    ;;
esac

command -v uv >/dev/null 2>&1 || {
  echo "uv not found: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
}

if [ "${2:-}" = "realsense" ]; then
  uv sync --extra "$EXTRA" --extra realsense
else
  uv sync --extra "$EXTRA"
fi

echo "[SegStudio] installed: $EXTRA${2:+ $2}"
echo "Start with: ./run.sh"
