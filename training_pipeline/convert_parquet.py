"""
Parquet to JSONL Converter
Converts existing training parquet files to JSONL format for fine-tuning.
Handles the DnD chat-turn format and math SFT data.
"""

import os
import sys
import json
import re
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("ERROR: pandas not installed. Run: pip install pandas pyarrow")
    sys.exit(1)


def parse_chat_turns(text: str) -> list:
    """Parse the custom chat-turn markup format from DnD parquets."""
    turns = []
    # Pattern: <|turn>role\ncontent<turn|>
    pattern = r'<\|turn\>(.*?)\n(.*?)<turn\|>'
    matches = re.findall(pattern, text, re.DOTALL)
    
    for role, content in matches:
        role = role.strip()
        content = content.strip()
        
        # Handle thinking blocks
        think_match = re.search(r'<\|think\|>(.*?)<channel\|>', content, re.DOTALL)
        if think_match:
            think_content = think_match.group(1).strip()
            # Remove thinking from main content
            content = re.sub(r'<\|think\|>.*?<channel\|>', '', content, flags=re.DOTALL).strip()
            if think_content:
                turns.append({"role": "assistant_think", "content": think_content})
        
        if content:
            if role == "system":
                turns.append({"role": "system", "content": content})
            elif role == "user":
                turns.append({"role": "user", "content": content})
            elif role == "model":
                turns.append({"role": "assistant", "content": content})
    
    return turns


def convert_dnd_parquet(parquet_path: str, output_path: str) -> dict:
    """Convert DnD training parquet to JSONL with proper chat format."""
    df = pd.read_parquet(parquet_path)
    
    converted = 0
    skipped = 0
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            text = row.get('text', '')
            if not text:
                skipped += 1
                continue
            
            turns = parse_chat_turns(text)
            if not turns:
                skipped += 1
                continue
            
            # Build messages array for chat format
            messages = []
            for turn in turns:
                if turn['role'] in ('system', 'user', 'assistant'):
                    messages.append({
                        "role": turn['role'],
                        "content": turn['content']
                    })
            
            if messages:
                f.write(json.dumps({"messages": messages}, ensure_ascii=False) + '\n')
                converted += 1
    
    return {"converted": converted, "skipped": skipped, "output": output_path}


def convert_math_parquet(parquet_path: str, output_path: str, max_rows: int = None) -> dict:
    """Convert math SFT parquet to JSONL chat format."""
    df = pd.read_parquet(parquet_path)
    
    if max_rows:
        df = df.head(max_rows)
    
    converted = 0
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            prompt = row.get('prompt', '')
            response = row.get('response', '')
            
            if not prompt or not response:
                continue
            
            messages = [
                {"role": "system", "content": "You are a precise mathematical reasoning assistant. Think through problems step by step."},
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response}
            ]
            
            f.write(json.dumps({"messages": messages}, ensure_ascii=False) + '\n')
            converted += 1
    
    return {"converted": converted, "output": output_path}


def convert_dpo_parquet(parquet_path: str, output_path: str) -> dict:
    """Convert DPO preference pair parquet to JSONL."""
    df = pd.read_parquet(parquet_path)
    
    converted = 0
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for idx, row in df.iterrows():
            prompt = row.get('prompt', '')
            chosen = row.get('chosen', '')
            rejected = row.get('rejected', '')
            
            if not prompt or not chosen or not rejected:
                continue
            
            entry = {
                "prompt": prompt,
                "chosen": chosen,
                "rejected": rejected
            }
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
            converted += 1
    
    return {"converted": converted, "output": output_path}


def convert_all_parquets(base_dir: str, output_dir: str) -> dict:
    """Convert all parquet files to JSONL."""
    os.makedirs(output_dir, exist_ok=True)
    
    results = {}
    
    # 1. DnD training parquets (the largest one - 600K)
    dnd_dir = os.path.join(base_dir, "dnd training")
    dnd_parquet = os.path.join(dnd_dir, "train-00000-of-00001-600k.parquet")
    if os.path.exists(dnd_parquet):
        print(f"Converting DnD 600K parquet...")
        out = os.path.join(output_dir, "dnd_training.jsonl")
        results['dnd_600k'] = convert_dnd_parquet(dnd_parquet, out)
        print(f"  -> {results['dnd_600k']['converted']} rows converted")
    
    # Also convert the 10K parquet for more data
    dnd_10k = os.path.join(dnd_dir, "train-00000-of-00001-10k.parquet")
    if os.path.exists(dnd_10k):
        print(f"Converting DnD 10K parquet...")
        out = os.path.join(output_dir, "dnd_training_10k.jsonl")
        results['dnd_10k'] = convert_dnd_parquet(dnd_10k, out)
        print(f"  -> {results['dnd_10k']['converted']} rows converted")
    
    # 2. Math SFT data (for precision/logic training)
    sft80k = os.path.join(base_dir, "training sft80k", "train.parquet")
    if os.path.exists(sft80k):
        print(f"Converting SFT 80K parquet (using all rows for math precision)...")
        out = os.path.join(output_dir, "math_sft.jsonl")
        results['math_sft'] = convert_math_parquet(sft80k, out)
        print(f"  -> {results['math_sft']['converted']} rows converted")
    
    # 3. Training pairs (math)
    pairs_train = os.path.join(base_dir, "training pairs", "train.parquet")
    if os.path.exists(pairs_train):
        print(f"Converting training pairs...")
        out = os.path.join(output_dir, "math_pairs.jsonl")
        results['math_pairs'] = convert_math_parquet(pairs_train, out)
        print(f"  -> {results['math_pairs']['converted']} rows converted")
    
    # 4. DPO pairs
    pairs_test = os.path.join(base_dir, "training pairs", "test.parquet")
    if os.path.exists(pairs_test):
        print(f"Converting DPO test pairs...")
        out = os.path.join(output_dir, "dpo_pairs.jsonl")
        results['dpo_pairs'] = convert_dpo_parquet(pairs_test, out)
        print(f"  -> {results['dpo_pairs']['converted']} rows converted")
    
    # 5. Abstention data (for knowing when to say "I don't know")
    abstention = os.path.join(base_dir, "training abstention", "train.parquet")
    if os.path.exists(abstention):
        print(f"Converting abstention parquet...")
        out = os.path.join(output_dir, "abstention.jsonl")
        results['abstention'] = convert_math_parquet(abstention, out)
        print(f"  -> {results['abstention']['converted']} rows converted")
    
    return results


if __name__ == "__main__":
    base_dir = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
    output_dir = os.path.join(base_dir, "training_pipeline", "output")
    
    print("=" * 80)
    print("Converting Parquet Files to JSONL")
    print("=" * 80)
    
    results = convert_all_parquets(base_dir, output_dir)
    
    # Summary
    print("\n" + "=" * 80)
    print("CONVERSION SUMMARY")
    print("=" * 80)
    total = 0
    for key, val in results.items():
        count = val.get('converted', 0)
        total += count
        print(f"  {key}: {count:,} rows")
    print(f"\n  TOTAL: {total:,} rows")
