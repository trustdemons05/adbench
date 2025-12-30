#!/bin/bash
# ============================================
# AdVisor Labeling - Vast.ai Runner
# Optimized for 2x H100/H200 GPUs
# ============================================

set -e

echo "========================================"
echo "AdVisor Labeling Pipeline"
echo "Model: Qwen2-VL-72B-Instruct (INT8)"
echo "========================================"

# Install requirements
echo "[1/5] Installing base dependencies..."
pip install -r requirements.txt --quiet

# CRITICAL: Install transformers from source for Qwen2-VL support
echo "[2/5] Installing transformers from source (required for Qwen2-VL)..."
pip install git+https://github.com/huggingface/transformers --quiet

# Enable faster HuggingFace downloads
export HF_HUB_ENABLE_HF_TRANSFER=1

# Check GPU availability
echo "[3/5] Checking GPUs..."
nvidia-smi --query-gpu=index,name,memory.total --format=csv

# Count GPUs
GPU_COUNT=$(nvidia-smi --query-gpu=count --format=csv,noheader | head -1)
echo "Detected $GPU_COUNT GPU(s)"

# Create output directory
mkdir -p output

echo "[4/5] Starting labeling..."

if [ "$GPU_COUNT" -ge 2 ]; then
    echo "Running on 2 GPUs in parallel..."
    
    # GPU 0: First half
    python vast_label.py \
        --image_dir images \
        --output_file output/labels_gpu0.json \
        --gpu_id 0 \
        --chunk_id 0 \
        --total_chunks 2 \
        --save_every 25 &
    PID0=$!
    
    # GPU 1: Second half  
    python vast_label.py \
        --image_dir images \
        --output_file output/labels_gpu1.json \
        --gpu_id 1 \
        --chunk_id 1 \
        --total_chunks 2 \
        --save_every 25 &
    PID1=$!
    
    # Wait for both
    wait $PID0 $PID1
    
    echo "[5/5] Merging results..."
    python merge_labels.py
    
else
    echo "Running on single GPU..."
    python vast_label.py \
        --image_dir images \
        --output_file output/final_labels.json \
        --gpu_id 0 \
        --save_every 25
fi

echo "========================================"
echo "COMPLETE!"
echo "Results saved to: output/final_labels.json"
echo "========================================"
