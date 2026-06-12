"""
Main Training Data Preparation Orchestrator
Combines all data sources into a unified training dataset.
"""

import os
import sys
import json
import glob
from pathlib import Path


def load_jsonl(path: str) -> list:
    """Load a JSONL file into a list of dicts."""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


def save_jsonl(data: list, path: str):
    """Save a list of dicts to JSONL."""
    with open(path, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + '\n')


def merge_training_datasets(output_dir: str) -> dict:
    """Merge all training data sources into unified dataset."""
    
    all_data = {
        "chat": [],      # Standard chat format (system/user/assistant)
        "dpo": [],       # DPO preference pairs
        "total": 0
    }
    
    # 1. Load GM training data (highest priority - custom generated)
    gm_file = os.path.join(output_dir, "gm_training_data.jsonl")
    if os.path.exists(gm_file):
        gm_data = load_jsonl(gm_file)
        all_data["chat"].extend(gm_data)
        print(f"  GM training data: {len(gm_data)} pairs")
    
    # 2. Load DnD training data (converted parquets)
    dnd_file = os.path.join(output_dir, "dnd_training.jsonl")
    if os.path.exists(dnd_file):
        dnd_data = load_jsonl(dnd_file)
        all_data["chat"].extend(dnd_data)
        print(f"  DnD training data: {len(dnd_data)} pairs")
    
    dnd_10k = os.path.join(output_dir, "dnd_training_10k.jsonl")
    if os.path.exists(dnd_10k):
        dnd_10k_data = load_jsonl(dnd_10k)
        all_data["chat"].extend(dnd_10k_data)
        print(f"  DnD 10K data: {len(dnd_10k_data)} pairs")
    
    # 3. Load math SFT data (for precision/logic - subset to avoid overwhelming D&D data)
    math_file = os.path.join(output_dir, "math_sft.jsonl")
    if os.path.exists(math_file):
        math_data = load_jsonl(math_file)
        # Take a subset - we want precision training but not to drown out D&D content
        subset_size = min(5000, len(math_data))
        math_subset = math_data[:subset_size]
        all_data["chat"].extend(math_subset)
        print(f"  Math SFT data (subset): {subset_size} pairs (of {len(math_data)} total)")
    
    # 4. Load DPO preference pairs
    dpo_file = os.path.join(output_dir, "dpo_pairs.jsonl")
    if os.path.exists(dpo_file):
        dpo_data = load_jsonl(dpo_file)
        all_data["dpo"].extend(dpo_data)
        print(f"  DPO preference pairs: {len(dpo_data)} pairs")
    
    # 5. Load abstention data (subset)
    abstention_file = os.path.join(output_dir, "abstention.jsonl")
    if os.path.exists(abstention_file):
        abst_data = load_jsonl(abstention_file)
        subset_size = min(2000, len(abst_data))
        abst_subset = abst_data[:subset_size]
        all_data["chat"].extend(abst_subset)
        print(f"  Abstention data (subset): {subset_size} pairs (of {len(abst_data)} total)")
    
    all_data["total"] = len(all_data["chat"])
    
    # Save unified datasets
    unified_chat = os.path.join(output_dir, "unified_chat_training.jsonl")
    save_jsonl(all_data["chat"], unified_chat)
    
    unified_dpo = os.path.join(output_dir, "unified_dpo_training.jsonl")
    save_jsonl(all_data["dpo"], unified_dpo)
    
    print(f"\nUnified chat training: {unified_chat}")
    print(f"Unified DPO training: {unified_dpo}")
    print(f"Total chat pairs: {all_data['total']}")
    print(f"Total DPO pairs: {len(all_data['dpo'])}")
    
    return all_data


def create_hf_dataset_config(output_dir: str):
    """Create a HuggingFace dataset loading script for the training data."""
    
    script = '''"""
Custom dataset loader for Pathfinder GM training data.
Usage: load_dataset("json", data_files={"train": "unified_chat_training.jsonl"})
"""
from datasets import load_dataset

def load_gm_dataset(data_dir: str = "."):
    """Load the unified GM training dataset."""
    dataset = load_dataset(
        "json",
        data_files={
            "train": f"{data_dir}/unified_chat_training.jsonl",
        },
        split="train"
    )
    return dataset

def load_dpo_dataset(data_dir: str = "."):
    """Load the DPO preference dataset."""
    dataset = load_dataset(
        "json",
        data_files={
            "train": f"{data_dir}/unified_dpo_training.jsonl",
        },
        split="train"
    )
    return dataset

if __name__ == "__main__":
    ds = load_gm_dataset()
    print(f"Chat dataset: {len(ds)} examples")
    print(f"Sample: {ds[0]}")
    
    dpo = load_dpo_dataset()
    print(f"DPO dataset: {len(dpo)} examples")
    print(f"Sample: {dpo[0]}")
'''
    
    config_path = os.path.join(output_dir, "load_dataset.py")
    with open(config_path, 'w', encoding='utf-8') as f:
        f.write(script)
    print(f"Dataset loader: {config_path}")


if __name__ == "__main__":
    base_dir = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
    output_dir = os.path.join(base_dir, "training_pipeline", "output")
    
    print("=" * 80)
    print("Merging Training Datasets")
    print("=" * 80)
    
    results = merge_training_datasets(output_dir)
    create_hf_dataset_config(output_dir)
    
    print("\n" + "=" * 80)
    print("DATASET SUMMARY")
    print("=" * 80)
    print(f"  Total chat training pairs: {results['total']:,}")
    print(f"  Total DPO pairs: {len(results['dpo']):,}")
    print(f"\n  Data sources:")
    print(f"    - GM-specific Q&A (combat, rules, worldbuilding, conversion)")
    print(f"    - DnD chat-turn training (existing parquets)")
    print(f"    - Math SFT (precision/logic, {5000} subset)")
    print(f"    - Abstention training (knowing limits)")
    print(f"    - DPO preference pairs (quality alignment)")
