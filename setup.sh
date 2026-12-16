#!/usr/bin/env bash
# Create ./venv and install requirements.txt.
# CPU PyTorch by default. For CUDA:
#   TORCH_INDEX=https://download.pytorch.org/whl/cu124 ./setup.sh

set -euo pipefail
cd "$(dirname "$0")"

if command -v python3 >/dev/null 2>&1; then
    PYTHON_CMD=python3
elif command -v python >/dev/null 2>&1; then
    PYTHON_CMD=python
else
    echo "Error: Python is not installed or not on PATH."
    exit 1
fi

python_version="$($PYTHON_CMD -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
echo "Found Python $python_version ($PYTHON_CMD)"
major="${python_version%%.*}"
minor="${python_version#*.}"
if [ "$major" -lt 3 ] || { [ "$major" -eq 3 ] && [ "$minor" -lt 9 ]; }; then
    echo "Error: Python 3.9 or newer is required."
    exit 1
fi
if [ "$major" -eq 3 ] && [ "$minor" -ge 14 ]; then
    echo "Warning: Python 3.14 may not have wheels for cvxpy or clarabel yet."
    echo "         Python 3.11 or 3.12 is the safer choice if this install starts compiling."
fi

if [ ! -d venv ]; then
    echo "Creating venv/"
    $PYTHON_CMD -m venv venv
else
    echo "Reusing existing venv/"
fi

if [ -x venv/bin/python ]; then
    VENV_PYTHON="venv/bin/python"
elif [ -x venv/Scripts/python.exe ]; then
    VENV_PYTHON="venv/Scripts/python.exe"
else
    echo "Error: venv was created but its Python executable is missing."
    exit 1
fi

echo "Upgrading pip"
"$VENV_PYTHON" -m pip install --upgrade pip

echo "Installing requirements.txt"
"$VENV_PYTHON" -m pip install -r requirements.txt

# After requirements, so a CUDA wheel is not replaced by the PyPI CPU build.
if [ -n "${TORCH_INDEX:-}" ]; then
    echo "Reinstalling PyTorch from $TORCH_INDEX"
    "$VENV_PYTHON" -m pip install --upgrade --force-reinstall torch torchvision --index-url "$TORCH_INDEX"
fi

echo "Checking imports"
"$VENV_PYTHON" -c "import torch, torchvision, numpy, scipy, matplotlib, h5py, pandas, sklearn, cvxpy, clarabel, tqdm, PIL, IPython, qdarts; print('ok', 'torch', torch.__version__)"

echo
echo "Setup complete."
echo "Activate with:  source venv/bin/activate"
echo "Then open notebooks/paper_results.ipynb with this venv as the kernel."
