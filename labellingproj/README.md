# AdVisor Labeling Project

**50K Ad Image Labeling with Qwen2-VL-72B**

## Quick Start

### 1. Upload to Vast.ai
```bash
# On your local machine
gdown <your-gdrive-folder-id> -O labellingproj.zip
unzip labellingproj.zip
```

### 2. Add your images
Place your images in the `images/` folder (or upload separately).

### 3. Run
```bash
chmod +x run.sh
./run.sh
```

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 1x H100 80GB | 2x H100/H200 |
| VRAM | 80GB | 160GB (2 GPUs) |
| Disk | 100GB | 150GB |
| RAM | 64GB | 128GB |

## Estimated Performance

| Setup | Time (50K images @ 15GB) | Cost |
|-------|--------------------------|------|
| 2x H100 | ~3-4 hours | ~$15-25 |
| 2x H200 | ~2-3 hours | ~$25-40 |

## Files

| File | Purpose |
|------|---------|
| `vast_label.py` | Main labeling script |
| `run.sh` | One-click runner (auto-detects GPUs) |
| `merge_labels.py` | Combines multi-GPU outputs |
| `requirements.txt` | Python dependencies |

## Output Format

Each image gets a structured JSON label:

```json
{
  "visual_analysis": {...},
  "persuasion_analysis": {...},
  "audience_targeting": {...},
  "effectiveness": {...},
  "metadata": {...}
}
```

## Resume Support

If the script crashes, just run `./run.sh` again. It automatically skips already-labeled images.

## Manual Usage

```bash
# Single GPU
python vast_label.py --image_dir images --output_file labels.json --gpu_id 0

# Specific chunk (for manual parallel runs)
python vast_label.py --image_dir images --output_file labels_0.json \
    --gpu_id 0 --chunk_id 0 --total_chunks 4
```

## Troubleshooting

| Issue | Solution |
|-------|----------|
| OOM Error | Use `--no_int8` to disable INT8 (needs more VRAM) |
| Slow download | Set `export HF_HUB_ENABLE_HF_TRANSFER=1` |
| JSON parse error | Check `output/` for partial results |
