#!/bin/bash
# MarkushGrapher 2.0 — Full Setup Script
#
# Usage:
#   bash setup.sh
#
# This script will:
#   1. Create a virtual environment (markushgrapher-env)
#   2. Install MarkushGrapher and dependencies
#   3. Clone and install required forks (transformers, MolScribe)
#   4. Install DECIMER Segmentation in a separate environment
#   5. Install mlx-vlm on Apple Silicon (optional, for fast ChemicalOCR)
#   6. Download model weights and MolScribe checkpoint

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv is required. Install it from https://docs.astral.sh/uv/"
    exit 1
fi

echo "=== MarkushGrapher 2.0 Setup ==="
echo ""

# Step 1: Virtual environment
if [ ! -d "markushgrapher-env" ]; then
    echo "[1/6] Creating virtual environment..."
    uv venv --python python3.10 markushgrapher-env
else
    echo "[1/6] Virtual environment already exists, skipping."
fi

# Step 2: Install MarkushGrapher
echo "[2/6] Installing MarkushGrapher..."
uv pip install --python markushgrapher-env/bin/python -e . -q

# Step 3: Clone and install forks
echo "[3/6] Installing transformers fork and MolScribe..."
if [ ! -d "external/transformers" ]; then
    git clone --quiet https://github.com/lucas-morin/transformers.git ./external/transformers
fi

if [ ! -d "external/MolScribe" ]; then
    git clone --quiet https://github.com/lucas-morin/MolScribe.git ./external/MolScribe
fi
uv pip install --python markushgrapher-env/bin/python -e ./external/MolScribe --no-deps -q

# Step 4: DECIMER Segmentation
echo "[4/6] Installing DECIMER Segmentation..."
if [ ! -d "decimer-env" ]; then
    uv venv --python python3.10 decimer-env
fi
uv pip install --python decimer-env/bin/python -e ./external/DECIMER-Image-Segmentation -q

# Step 5: Apple Silicon — install mlx-vlm
echo "[5/6] Checking for Apple Silicon..."
if markushgrapher-env/bin/python -c "import torch; assert torch.backends.mps.is_available()" 2>/dev/null; then
    echo "       Apple Silicon detected, installing mlx-vlm..."
    uv pip install --python markushgrapher-env/bin/python mlx-vlm -q
else
    echo "       Not Apple Silicon (or MPS unavailable), skipping mlx-vlm."
fi

# Pin dependencies that must win over mlx-vlm / other package pulls:
#   - The custom transformers fork must be active (mlx-vlm pulls stock transformers >= 5.x)
#   - torch 2.2.0 requires numpy < 2 (numpy 2.x breaks torch.tensor() on numpy dtypes)
#   - pyonmttok 1.38.x is missing libOpenNMTTokenizer.dylib on macOS; 1.37.1 bundles it
#   - MolScribe requires OpenNMT-py == 2.2.0 exactly
echo "       Pinning numpy<2, pyonmttok==1.37.1, OpenNMT-py==2.2.0..."
uv pip install --python markushgrapher-env/bin/python "numpy<2" "pyonmttok==1.37.1" "OpenNMT-py==2.2.0" -q
# Reinstall the transformers fork last so it wins over any stock version pulled above
uv pip install --python markushgrapher-env/bin/python -e ./external/transformers -q

# Step 6: Download model weights
echo "[6/6] Downloading model weights..."
if [ ! -d "models/markushgrapher-2" ]; then
    markushgrapher-env/bin/huggingface-cli download docling-project/MarkushGrapher-2 --local-dir ./models/markushgrapher-2
else
    echo "       MarkushGrapher-2 weights already downloaded."
fi

if [ ! -d "models/chemicalocr" ]; then
    markushgrapher-env/bin/huggingface-cli download docling-project/ChemicalOCR --local-dir ./models/chemicalocr
else
    echo "       ChemicalOCR weights already downloaded."
fi

if [ ! -f "external/MolScribe/ckpts/swin_base_char_aux_1m680k.pth" ]; then
    mkdir -p external/MolScribe/ckpts
    wget -q https://huggingface.co/yujieq/MolScribe/resolve/main/swin_base_char_aux_1m680k.pth -P ./external/MolScribe/ckpts/
else
    echo "       MolScribe weights already downloaded."
fi

echo ""
echo "=== Setup complete ==="
echo ""
echo "To activate the environment:"
echo "  source markushgrapher-env/bin/activate"
echo "  source decimer-env/bin/activate  # for DECIMER Segmentation"
echo ""
echo "To run inference:"
echo "  bash scripts/inference/inference.sh ./data/images"
