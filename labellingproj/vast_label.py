#!/usr/bin/env python3
"""
AdVisor Labeling Script - Qwen2-VL-72B
Optimized for 2x H100/H200 GPUs on Vast.ai

Usage:
    # Single GPU:
    python vast_label.py --image_dir images --output_file labels.json --gpu_id 0

    # Multi-GPU (use run.sh for convenience):
    python vast_label.py --image_dir images --output_file labels_0.json --gpu_id 0 --chunk_id 0 --total_chunks 2
"""

import os
import json
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import argparse

# ============== CONFIGURATION ==============
MODEL_ID = "Qwen/Qwen2-VL-72B-Instruct"

# For lower VRAM, uncomment one of these:
# MODEL_ID = "Qwen/Qwen2-VL-7B-Instruct"  # 7B version (fits on single 24GB GPU)

SYSTEM_PROMPT = """You are an expert advertising analyst. Analyze this advertisement image and provide a detailed JSON analysis.

IMPORTANT: Output ONLY the raw JSON object. No markdown, no code blocks, no explanation.

Use this exact schema:
{
  "visual_analysis": {
    "primary_subject": "Description of the main visual anchor",
    "product_placement": "Spatial location and prominence of the product",
    "color_psychology": {
      "dominant_colors": ["Color1", "Color2"],
      "emotional_impact": "e.g., Urgency, Trust, Calm"
    },
    "text_analysis": {
      "headline": "OCR of main headline text",
      "call_to_action": "Detected CTA button/text",
      "text_image_coherence": 0.0 to 1.0
    },
    "composition": "Rule of thirds, Z-pattern, Golden ratio, etc."
  },
  "persuasion_analysis": {
    "techniques": ["Technique1", "Technique2"],
    "primary_appeal": "Rational vs Emotional vs Moral",
    "explanation": "Why these techniques are used"
  },
  "audience_targeting": {
    "demographics": "Target age, gender, location, income",
    "psychographics": "Interests, values, lifestyle",
    "confidence": 0.0 to 1.0
  },
  "effectiveness": {
    "design_quality_score": 1 to 10,
    "design_quality_breakdown": {"balance": 1-10, "hierarchy": 1-10, "contrast": 1-10},
    "predicted_effectiveness_score": 1 to 10,
    "predicted_effectiveness_reasoning": "Why it will/won't be effective"
  },
  "metadata": {
    "ad_type": "Print/Digital/Outdoor/Social",
    "industry": "Industry category",
    "brand": "Brand name if identifiable"
  }
}"""

# ============== MODEL LOADING ==============
def setup_model(gpu_id=0, use_int8=True):
    """Load Qwen2-VL model with INT8 quantization for H100/H200"""
    print(f"Loading {MODEL_ID} on GPU {gpu_id}...")
    device = f"cuda:{gpu_id}"
    
    load_kwargs = {
        "torch_dtype": torch.bfloat16,
        "device_map": device,
        "trust_remote_code": True,
    }
    
    if use_int8:
        print("Using INT8 quantization (recommended for 72B on H100)")
        load_kwargs["load_in_8bit"] = True
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        **load_kwargs
    )
    
    processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)
    
    print(f"Model loaded successfully on {device}")
    return model, processor, device


def process_image(model, processor, device, image_path):
    """Process a single image and return structured JSON label"""
    try:
        # Prepare messages in Qwen2-VL format
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": SYSTEM_PROMPT}
                ]
            }
        ]
        
        # Process inputs
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt"
        ).to(device)
        
        # Generate
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        
        # Decode output (remove input tokens)
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output = processor.batch_decode(
            generated_ids_trimmed, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]
        
        # Parse JSON from response
        response_text = output.strip()
        
        # Clean up markdown if present
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0].strip()
        elif "```" in response_text:
            response_text = response_text.split("```")[1].split("```")[0].strip()
        
        # Extract JSON
        start = response_text.find('{')
        end = response_text.rfind('}')
        if start != -1 and end != -1:
            json_str = response_text[start:end+1]
            return json.loads(json_str)
        else:
            return {"error": "No JSON found", "raw": response_text[:500]}
            
    except Exception as e:
        return {"error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="AdVisor Image Labeling with Qwen2-VL-72B")
    parser.add_argument("--image_dir", type=str, required=True, help="Path to images folder")
    parser.add_argument("--output_file", type=str, required=True, help="Output JSON file path")
    parser.add_argument("--gpu_id", type=int, default=0, help="GPU ID to use")
    parser.add_argument("--chunk_id", type=int, default=0, help="Chunk ID for parallel processing")
    parser.add_argument("--total_chunks", type=int, default=1, help="Total number of chunks")
    parser.add_argument("--no_int8", action="store_true", help="Disable INT8 quantization")
    parser.add_argument("--save_every", type=int, default=25, help="Save checkpoint every N images")
    args = parser.parse_args()
    
    print("=" * 60)
    print("AdVisor Labeling - Qwen2-VL-72B")
    print(f"Worker {args.chunk_id + 1}/{args.total_chunks} on GPU {args.gpu_id}")
    print("=" * 60)
    
    # Find all images
    valid_exts = {'.jpg', '.jpeg', '.png', '.webp', '.gif', '.bmp'}
    all_images = []
    for root, _, files in os.walk(args.image_dir):
        for f in files:
            if os.path.splitext(f)[1].lower() in valid_exts:
                all_images.append(os.path.join(root, f))
    
    all_images.sort()  # Deterministic order
    print(f"Found {len(all_images)} total images")
    
    # Split for this chunk
    chunk_size = len(all_images) // args.total_chunks
    start_idx = args.chunk_id * chunk_size
    end_idx = start_idx + chunk_size if args.chunk_id < args.total_chunks - 1 else len(all_images)
    
    my_images = all_images[start_idx:end_idx]
    print(f"This chunk: {len(my_images)} images (indices {start_idx} to {end_idx})")
    
    # Load model
    model, processor, device = setup_model(args.gpu_id, use_int8=not args.no_int8)
    
    # Load existing results (for resume capability)
    results = {}
    if os.path.exists(args.output_file):
        try:
            with open(args.output_file, 'r') as f:
                results = json.load(f)
            print(f"Resuming: loaded {len(results)} existing labels")
        except Exception as e:
            print(f"Could not load existing file: {e}, starting fresh")
    
    # Process images
    skipped = 0
    processed = 0
    errors = 0
    
    for i, img_path in enumerate(tqdm(my_images, desc=f"GPU {args.gpu_id}")):
        fname = os.path.basename(img_path)
        
        # Skip if already processed
        if fname in results:
            skipped += 1
            continue
        
        # Process image
        label = process_image(model, processor, device, img_path)
        results[fname] = label
        
        if "error" in label:
            errors += 1
        else:
            processed += 1
        
        # Checkpoint save
        if (processed + errors) % args.save_every == 0:
            with open(args.output_file, 'w') as f:
                json.dump(results, f, indent=2)
            tqdm.write(f"Checkpoint saved: {len(results)} labels")
    
    # Final save
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("=" * 60)
    print(f"DONE! Chunk {args.chunk_id}")
    print(f"  Processed: {processed}")
    print(f"  Skipped (already done): {skipped}")
    print(f"  Errors: {errors}")
    print(f"  Total labels: {len(results)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
