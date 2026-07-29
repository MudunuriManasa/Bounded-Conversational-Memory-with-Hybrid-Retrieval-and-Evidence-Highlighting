#!/usr/bin/env bash
# ============================================================
# run_locomo.sh  —  run LoCoMo v5 experiment on the server
#
# Usage:
#   cd ~/locomo_v5
#   bash run_locomo.sh                    # full run (background recommended)
#   nohup bash run_locomo.sh &            # background
#   bash run_locomo.sh --quick            # quick test: 10 QA, C2+C6 only
#   bash run_locomo.sh --output-dir /media/scratch/ckiran/locomo_v5/results
# ============================================================
set -euo pipefail

# ---- All paths on scratch (nothing written to home) ---------
SCRATCH="/media/scratch/ckiran/locomo_v5"
OUTPUT_DIR="$SCRATCH/results"
HF_CACHE="$SCRATCH/hf_cache"
NLTK_DIR="$SCRATCH/nltk_data"
VENV="$HOME/venvs/experiment"

# ---- Run defaults -------------------------------------------
MAX_QA=30
CONDITIONS="all"
MODEL="Qwen/Qwen2.5-3B-Instruct"
EMBED_MODEL="BAAI/bge-m3"
RERANKER="cross-encoder/ms-marco-MiniLM-L-6-v2"
PREFIX="cpp_locomo_v5"

# ---- Parse flags --------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick)
            MAX_QA=10
            CONDITIONS="C2_flat_retrieval,C6_advanced_hybrid"
            PREFIX="cpp_locomo_v5_quick"
            shift ;;
        --output-dir)     OUTPUT_DIR="$2";   shift 2 ;;
        --max-qa)          MAX_QA="$2";      shift 2 ;;
        --conditions)     CONDITIONS="$2";  shift 2 ;;
        --model)          MODEL="$2";        shift 2 ;;
        --embed-model)    EMBED_MODEL="$2";  shift 2 ;;
        --reranker-model) RERANKER="$2";     shift 2 ;;
        --prefix)         PREFIX="$2";       shift 2 ;;
        *) echo "Unknown flag: $1"; exit 1 ;;
    esac
done

# ---- Activate venv ------------------------------------------
source "$VENV/bin/activate"
echo "Python : $(which python)"

# ---- Export environment (keeps home quota safe) -------------
export HF_HOME="$HF_CACHE"
export TRANSFORMERS_CACHE="$HF_CACHE"
export HF_DATASETS_CACHE="$HF_CACHE"
export NLTK_DATA="$NLTK_DIR"
export TMPDIR="$SCRATCH/tmp"
mkdir -p "$OUTPUT_DIR" "$HF_CACHE" "$NLTK_DIR" "$TMPDIR"

# ---- GPU check ----------------------------------------------
python -c "
import torch
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        mem  = torch.cuda.get_device_properties(i).total_memory / 1e9
        print(f'  GPU {i}: {name}  ({mem:.1f} GB)')
else:
    print('  WARNING: No CUDA GPU — will be very slow on CPU')
"

# ---- Disk space check ---------------------------------------
echo ""
echo "Disk space check:"
df -h "$SCRATCH" | tail -1 | awk '{print "  Scratch: "$4" free of "$2}'
df -h "$HOME"    | tail -1 | awk '{print "  Home:    "$4" free of "$2}'

# ---- Print config -------------------------------------------
echo ""
echo "========================================"
echo " LoCoMo v5 — Experiment Run"
echo "========================================"
echo "  scratch     : $SCRATCH"
echo "  output_dir  : $OUTPUT_DIR"
echo "  hf_cache    : $HF_CACHE"
echo "  max_qa      : $MAX_QA"
echo "  conditions  : $CONDITIONS"
echo "  model       : $MODEL"
echo "========================================"
echo ""

# ---- Run ----------------------------------------------------
START=$(date +%s)

python "$SCRATCH/cpp_locomo_v5.py" \
    --output-dir    "$OUTPUT_DIR"   \
    --max-qa        "$MAX_QA"       \
    --conditions    "$CONDITIONS"   \
    --model         "$MODEL"        \
    --embed-model   "$EMBED_MODEL"  \
    --reranker-model "$RERANKER"    \
    --prefix        "$PREFIX"

END=$(date +%s)
ELAPSED=$(( END - START ))
MINS=$(( ELAPSED / 60 ))
SECS=$(( ELAPSED % 60 ))

# ---- Summary ------------------------------------------------
echo ""
echo "========================================"
echo " Run complete in ${MINS}m ${SECS}s"
echo ""
echo " Output files:"
ls -lh "$OUTPUT_DIR"/ 2>/dev/null || echo "  (none found)"
echo ""
HOST=$(hostname -f 2>/dev/null || hostname)
echo " SCP results to local machine:"
echo "   scp '${USER}@${HOST}:${OUTPUT_DIR}/*.json' ."
echo "   scp '${USER}@${HOST}:${OUTPUT_DIR}/*.csv'  ."
echo "   scp '${USER}@${HOST}:${OUTPUT_DIR}/*.log'  ."
echo ""
echo " Or all at once:"
echo "   scp -r '${USER}@${HOST}:${OUTPUT_DIR}' ./locomo_results"
echo "========================================"
