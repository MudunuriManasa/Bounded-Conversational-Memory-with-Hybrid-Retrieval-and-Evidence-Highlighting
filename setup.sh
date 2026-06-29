#!/usr/bin/env bash
# ============================================================
# setup.sh  —  server setup with scratch storage
# All large files (models, cache, results) go to /media/scratch
# Symlinks are created at ~/locomo_v5 for easy access
# ============================================================
set -euo pipefail

SCRATCH="/media/scratch/ckiran/locomo_v5"
PROJECT_LINK="$HOME/locomo_v5"
VENV="$HOME/venvs/experiment"
PYTHON="${PYTHON:-python3}"

echo "========================================"
echo " LoCoMo v5 — Server Setup"
echo " Scratch : $SCRATCH"
echo " Link    : $PROJECT_LINK"
echo "========================================"

# 1. Create scratch directories
echo "[1/5] Creating scratch directories..."
mkdir -p "$SCRATCH/results"
mkdir -p "$SCRATCH/hf_cache"
mkdir -p "$SCRATCH/nltk_data"
echo "      Done: $SCRATCH/"

# 2. Symlink scratch → home
echo "[2/5] Creating symlink $PROJECT_LINK -> $SCRATCH ..."
if [ -L "$PROJECT_LINK" ]; then
    echo "      Symlink already exists — skipping."
elif [ -e "$PROJECT_LINK" ]; then
    echo "      WARNING: $PROJECT_LINK already exists and is not a symlink. Skipping."
else
    ln -s "$SCRATCH" "$PROJECT_LINK"
    echo "      Done."
fi

# 3. Copy experiment files into scratch
echo "[3/5] Copying experiment files to $SCRATCH ..."
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for f in cpp_locomo_v5.py run_locomo.sh requirements.txt; do
    if [ -f "$SCRIPT_DIR/$f" ]; then
        cp "$SCRIPT_DIR/$f" "$SCRATCH/$f"
        echo "      Copied: $f"
    fi
done

# 4. Install dependencies into existing venv
echo "[4/5] Installing dependencies into $VENV ..."
if [ ! -d "$VENV" ]; then
    echo "ERROR: venv not found at $VENV"
    echo "       Available venvs: $(ls ~/venvs/ 2>/dev/null || echo none)"
    exit 1
fi
source "$VENV/bin/activate"
echo "      Activated: $(which python)"
pip install --upgrade pip --quiet
pip install -r "$SCRATCH/requirements.txt" --quiet
echo "      Dependencies installed."

# 5. Download NLTK data to scratch
echo "[5/5] Downloading NLTK data to $SCRATCH/nltk_data ..."
NLTK_DATA="$SCRATCH/nltk_data" python -c "
import os, nltk
nltk.data.path.insert(0, os.environ['NLTK_DATA'])
for pkg in ['punkt', 'punkt_tab', 'wordnet']:
    nltk.download(pkg, download_dir=os.environ['NLTK_DATA'], quiet=True)
print('      NLTK data ready.')
"

echo ""
echo "========================================"
echo " Setup complete."
echo ""
echo " Scratch layout:"
echo "   $SCRATCH/"
echo "   ├── cpp_locomo_v5.py"
echo "   ├── run_locomo.sh"
echo "   ├── results/          <- JSON, CSV, logs land here"
echo "   ├── hf_cache/         <- HuggingFace models (~9GB cached here)"
echo "   └── nltk_data/"
echo ""
echo " Home symlink:  ~/locomo_v5  ->  $SCRATCH"
echo ""
echo " Next steps:"
echo "   cd ~/locomo_v5"
echo "   bash run_locomo.sh"
echo "========================================"
