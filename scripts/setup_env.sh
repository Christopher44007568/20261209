#!/usr/bin/env bash
# Reproducible environment setup for the fused weighted CE package.
# Works on the evaluation image (Ubuntu 24.04, CPU-only) and on a normal
# Linux/macOS Python 3.10+ environment.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if python3 -c "import torch, pytest" >/dev/null 2>&1; then
  echo "[setup] torch and pytest already importable"
  python3 -c "import torch; print('[setup] torch', torch.__version__)"
  exit 0
fi

# The evaluation runner may use an isolated HOME while the packages were
# installed into the standard WSL user site (/home/<user>/.local).
for site in \
  "$HOME/.local/lib/python3.12/site-packages" \
  "/home/${USER:-hj}/.local/lib/python3.12/site-packages"; do
  if [ -d "$site/torch" ] && PYTHONPATH="$site${PYTHONPATH:+:$PYTHONPATH}" \
      python3 -c "import torch, pytest" >/dev/null 2>&1; then
    echo "[setup] reusing existing packages at $site"
    exit 0
  fi
done

if ! python3 -m pip --version >/dev/null 2>&1; then
  echo "[setup] pip missing; bootstrapping with get-pip.py"
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
  python3 /tmp/get-pip.py --user
fi

# CPU wheel keeps the install small and avoids the CUDA dependency bundle.
python3 -m pip install --user --break-system-packages \
  "torch>=2.1" --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install --user --break-system-packages "pytest>=8" "numpy>=1.24"

echo "[setup] done"
