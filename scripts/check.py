#!/usr/bin/env python3
"""统一检查入口：Python 测试 + ruff + 前端模块回归。

用法：
  .venv/bin/python scripts/check.py            # 全部
  .venv/bin/python scripts/check.py --no-js    # 跳过前端（无 Node 时）
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JS_TESTS = [
    "tests/test_example_learning.mjs",
    "tests/test_train_tuning.mjs",
    "tests/test_train_polling.mjs",
    "tests/test_live_polling.mjs",
    "tests/test_editor_save.mjs",
    "tests/test_geometry.mjs",
]


def run(label: str, cmd: list[str]) -> bool:
    print(f"\n== {label}")
    started = time.monotonic()
    try:
        code = subprocess.run(cmd, cwd=ROOT).returncode
    except FileNotFoundError:
        print(f"[FAIL] command not found: {cmd[0]}")
        return False
    elapsed = time.monotonic() - started
    print(f"[{'PASS' if code == 0 else 'FAIL'}] {label} ({elapsed:.1f}s)")
    return code == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-js", action="store_true", help="skip frontend Node tests")
    args = ap.parse_args()

    results = []
    results.append(run("Python tests", [sys.executable, "-m", "pytest", "tests"]))
    results.append(run("ruff", [sys.executable, "-m", "ruff", "check", "."]))

    if not args.no_js:
        node = shutil.which("node")
        if node is None:
            print("\n[FAIL] node not found; install Node 20+ or use --no-js")
            results.append(False)
        else:
            for test in JS_TESTS:
                results.append(run(
                    f"JS {test}", [node, "--experimental-vm-modules", test]))

    passed = sum(results)
    failed = len(results) - passed
    print(f"\n== Summary: {passed} passed, {failed} failed")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
