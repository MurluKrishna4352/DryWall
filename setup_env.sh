#!/usr/bin/env bash
# setup_env.sh
# One-shot environment setup for the drywall prompted-segmentation project.
# Works natively on Linux/macOS; on Windows use Git Bash or WSL to run this,
# or copy each command manually into your Anaconda Prompt.

set -e  # Exit immediately on any error

echo "=== Step 1: Create conda environment (Python 3.11) ==="
conda create -n drywall python=3.11 -y

echo "=== Step 2: Activate environment ==="
# NOTE: 'conda activate' only works inside an interactive shell.
# If this script is run non-interactively, activate manually after it completes.
conda activate drywall

echo "=== Step 3: Install PyTorch with CUDA 12.6 ==="
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126

echo "=== Step 4: Install remaining dependencies ==="
pip install -r requirements.txt

echo "=== Step 5: Verify GPU availability ==="
python -c "
import torch
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')
print('PyTorch version:', torch.__version__)
"

echo "=== Setup complete! Activate the environment with: conda activate drywall ==="
