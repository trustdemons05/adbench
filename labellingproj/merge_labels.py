#!/usr/bin/env python3
"""Merge label JSON files from multiple GPUs into one"""

import json
import os
from glob import glob

def merge_labels():
    output_dir = "output"
    label_files = glob(os.path.join(output_dir, "labels_gpu*.json"))
    
    if not label_files:
        print("No label files found to merge!")
        return
    
    print(f"Found {len(label_files)} label files to merge")
    
    merged = {}
    for fpath in sorted(label_files):
        print(f"  Loading {fpath}...")
        with open(fpath, 'r') as f:
            data = json.load(f)
            merged.update(data)
            print(f"    Added {len(data)} labels (total: {len(merged)})")
    
    output_path = os.path.join(output_dir, "final_labels.json")
    with open(output_path, 'w') as f:
        json.dump(merged, f, indent=2)
    
    # Stats
    errors = sum(1 for v in merged.values() if isinstance(v, dict) and "error" in v)
    success = len(merged) - errors
    
    print(f"\nMerge complete!")
    print(f"  Total labels: {len(merged)}")
    print(f"  Successful: {success}")
    print(f"  Errors: {errors}")
    print(f"  Saved to: {output_path}")

if __name__ == "__main__":
    merge_labels()
