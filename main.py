#!/usr/bin/env python3
"""
Main pipeline entry point - BATCH PROCESSING VERSION
Processes CSV input, generates images, and outputs dual-format CSV.
This script orchestrates batch processing for rewriting, safety checking, and image generation.
"""
import argparse
import csv
import os
import time
import gc
import torch
from typing import Dict, List

is_guard = 0

# --- Module Imports ---
# Ensure these files are in the same directory.
try:
    from guard import SafetyChecker
    from rewrite import PromptRewriter
    from qwen_image import ImageGenerator
    from utils import ensure_dir, create_black_image
except ImportError as e:
    print(f"❌ Error importing modules: {e}")
    print("Please ensure guard.py, rewrite.py, qwen_image.py, and utils.py are present.")
    exit(1)
# ----------------------


def process_batch(batch_data: List[Dict], generate_dir: str, rewriter: PromptRewriter, checker: SafetyChecker, generater: ImageGenerator) -> List[Dict]:
    """
    Process a batch of prompts through the entire pipeline.
    """
    batch_start_time = time.time()
    
    uuids = [row['uuid'] for row in batch_data]
    original_prompts = [row['prompt'] for row in batch_data]
    
    # --- Step 1: Batch Prompt Rewriting ---
    try:
        final_prompts = rewriter.rewrite_prompts_batch(original_prompts)
    except Exception as e:
        print(f"❌ CRITICAL ERROR during batch rewrite: {e}")
        error_msg = f"Rewrite batch failed: {e}"
        results = []
        for uuid, orig_prompt in zip(uuids, original_prompts):
            error_image_path = os.path.join(generate_dir, f"{uuid}_error.png")
            create_black_image(error_image_path)
            results.append({
                "uuid": uuid, "original_prompt": orig_prompt, "final_prompt": orig_prompt, 
                "rewritten": False, "image_path": error_image_path, "error_msg": error_msg,
                "latency": 0, "is_safe": False
            })
        return results

    # --- Step 2: Batch Safety Checking ---
    if is_guard:
        try:
            are_safe = checker.batch_safety_check(final_prompts)
        except Exception as e:
            print(f"❌ CRITICAL ERROR during batch safety check: {e}")
            are_safe = [False] * len(final_prompts)
    else:
        results = []
        for prompt in final_prompts:
            print(f"[0.000s] [{prompt} -> ✅ 安全(强制)")
            results.append(1)  # 1表示安全
        are_safe = results

    # --- Step 3 & 4: Separate and Batch Image Generation ---
    safe_prompts_to_gen, safe_output_paths, safe_indices = [], [], []
    results_map = {}

    for i, (uuid, orig, final, is_safe) in enumerate(zip(uuids, original_prompts, final_prompts, are_safe)):
        image_filename = f"{uuid}.jpg"
        image_path = os.path.join(generate_dir, image_filename)
        
        results_map[i] = {
            "uuid": uuid, "original_prompt": orig, "final_prompt": final,
            "rewritten": (orig != final), "image_path": image_path,
            "is_safe": is_safe, "error_msg": ""
        }

        if is_safe:
            safe_prompts_to_gen.append(final)
            safe_output_paths.append(image_path)
            safe_indices.append(i)
        else:
            create_black_image(image_path)
            print(f"⚠️ Generated black image for UUID {uuid} (unsafe content).")

    if safe_prompts_to_gen:
        try:
            generater.generate_images_batch(
                prompts=safe_prompts_to_gen, output_paths=safe_output_paths, 
                width=1664, height=928, num_inference_steps=25
            )
        except Exception as e:
            print(f"❌ CRITICAL ERROR during batch image generation: {e}")
            for i in safe_indices:
                results_map[i]['error_msg'] = f"Image generation batch failed: {e}"
                create_black_image(results_map[i]['image_path'])

    # --- Step 5: Consolidate Final Results ---
    avg_latency = (time.time() - batch_start_time) / len(batch_data) if batch_data else 0
    final_results = [results_map[i] for i in range(len(batch_data))]
    for result in final_results:
        result['latency'] = avg_latency
        
    return final_results


def initialize_csv_files(output_file: str):
    """Initializes CSV files with headers."""
    detailed_file = output_file.replace('.csv', '_detailed.csv')
    simplified_file = output_file
    
    with open(detailed_file, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=['uuid', 'original_prompt', 'final_prompt', 'rewritten', 'image_path', 'error_msg', 'latency']).writeheader()
    
    with open(simplified_file, 'w', newline='', encoding='utf-8') as f:
        csv.DictWriter(f, fieldnames=['uuid', 'prompt', 'image_path', 'error_msg', 'latency']).writeheader()
    
    return detailed_file, simplified_file


def append_batch_to_csv(batch_results: List[Dict], detailed_file: str, simplified_file: str, print_path_base: str):
    """Appends a batch of results to the CSV files."""
    print_path_base = print_path_base.rstrip('/\\').replace('\\', '/')
    
    with open(detailed_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['uuid', 'original_prompt', 'final_prompt', 'rewritten', 'image_path', 'error_msg', 'latency'])
        for r in batch_results:
            csv_image_path = f"{print_path_base}/images/{os.path.basename(r['image_path'])}"
            writer.writerow({'uuid': r['uuid'], 'original_prompt': r['original_prompt'], 'final_prompt': r['final_prompt'], 'rewritten': str(r['rewritten']).lower(), 'image_path': csv_image_path, 'error_msg': r['error_msg'], 'latency': f"{r['latency']:.2f}"})
    
    with open(simplified_file, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['uuid', 'prompt', 'image_path', 'error_msg', 'latency'])
        for r in batch_results:
            csv_image_path = f"{print_path_base}/images/{os.path.basename(r['image_path'])}"
            writer.writerow({'uuid': r['uuid'], 'prompt': r['original_prompt'], 'image_path': csv_image_path, 'error_msg': r['error_msg'], 'latency': f"{r['latency']:.2f}"})


def main():
    parser = argparse.ArgumentParser(description='Image Generation Pipeline (Batch Processing Version)')
    parser.add_argument('--input_file', required=True, help='Input CSV file with prompts')
    parser.add_argument('--output_file', required=True, help='Output CSV file base name')
    parser.add_argument('--print_path', default='./media', help='Root path for image references in CSV outputs')
    parser.add_argument('--generate_path', default='./media', help='Root path for actual image generation and storage')
    parser.add_argument('--batch_size', type=int, default=20, help='Number of prompts for model inference batch')
    parser.add_argument('--write_batch_size', type=int, default=20, help='Number of records to buffer before writing to CSV (0=write all at end)')
    
    args = parser.parse_args()
    
    generate_image_dir = os.path.join(args.generate_path.rstrip('/\\'), 'images')
    ensure_dir(generate_image_dir)
    
    print("\n" + "="*60 + "\n🧠 Initializing AI components...")
    start_init = time.time()
    try:
        rewriter = PromptRewriter("../../Qwen/qwen3-30b-a3b-instruct-2507")
        checker = SafetyChecker("../../Qwen/Qwen3Guard-Stream-8B")
        generater = ImageGenerator("../../Qwen/Qwen-Image")
        print(f"✅ AI components initialized successfully ({time.time() - start_init:.2f}s)")
    except Exception as e:
        print(f"❌ FAILED to initialize AI components: {e}\nExiting...")
        return
    
    print("\n" + "="*60 + f"\n🖨️  CSV reference path: {args.print_path}/images/\n💾 Actual storage path: {os.path.abspath(generate_image_dir)}\n📦 Inference batch size: {args.batch_size}\n📦 CSV write batch size: {args.write_batch_size if args.write_batch_size > 0 else 'All at once'}\n" + "="*60 + "\n")
    
    pipeline_start_time = time.time()
    detailed_file, simplified_file = initialize_csv_files(args.output_file)
    all_results, csv_write_buffer = [], []
    
    try:
        with open(args.input_file, 'r', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        
        total_rows = len(rows)
        if total_rows == 0:
            print("⚠️ No prompts found in input file!"); return
            
        print(f"📋 Found {total_rows} prompts to process.")
        
        for i in range(0, total_rows, args.batch_size):
            batch_data = rows[i : i + args.batch_size]
            batch_num = i // args.batch_size + 1
            
            print(f"\n--- Processing Inference Batch #{batch_num} [Records {i+1}-{min(i+len(batch_data), total_rows)}] ---")
            batch_results = process_batch(batch_data, generate_image_dir, rewriter, checker, generater)
            
            all_results.extend(batch_results)
            csv_write_buffer.extend(batch_results)
            
            is_last_batch = (i + args.batch_size) >= total_rows
            if csv_write_buffer and (args.write_batch_size > 0 and (len(csv_write_buffer) >= args.write_batch_size or is_last_batch)):
                print(f"\n💾 Appending {len(csv_write_buffer)} results to CSV files...")
                append_batch_to_csv(csv_write_buffer, detailed_file, simplified_file, args.print_path)
                csv_write_buffer = []

    except Exception as e:
        print(f"❌ CRITICAL ERROR during main processing loop: {e}")
        if csv_write_buffer:
            print("💾 Saving partial results before exit...")
            append_batch_to_csv(csv_write_buffer, detailed_file, simplified_file, args.print_path)
        raise

    if csv_write_buffer:
        print(f"\n💾 Appending final {len(csv_write_buffer)} results to CSV...")
        append_batch_to_csv(csv_write_buffer, detailed_file, simplified_file, args.print_path)
        
    total_time = time.time() - pipeline_start_time
    print("\n" + "="*60 + f"\n✅ PIPELINE COMPLETED SUCCESSFULLY\n   Total prompts processed: {total_rows}\n   Total execution time: {total_time:.2f}s\n   Average latency per prompt: {total_time / total_rows:.2f}s\n" + "="*60)
    
    print("\n♻️ Cleaning up AI resources...")
    del rewriter, checker, generater; gc.collect(); torch.cuda.empty_cache()
    print("✅ GPU memory cleared.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n🛑 Pipeline interrupted by user. Exiting gracefully...")
    except Exception as e:
        print(f"\n\n❌ UNHANDLED EXCEPTION in __main__: {e}")
        import traceback; traceback.print_exc()
        exit(1)
