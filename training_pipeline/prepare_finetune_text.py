"""Convert chat training data to continuous text for llama.cpp fine-tuning."""
import json, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT = os.path.join(PROJECT_ROOT, "training_data", "unified_chat_training.jsonl")
OUTPUT = os.path.join(PROJECT_ROOT, "training_data", "finetune_corpus.txt")

SYSTEM_PROMPT = """You are a master Pathfinder 1st Edition Game Master and Forgotten Realms expert. You follow the rules precisely, narrate vividly, and manage combat with strict action economy."""

count = 0
with open(OUTPUT, 'w', encoding='utf-8') as out:
    # Write system prompt header
    out.write(f"<|system|>\n{SYSTEM_PROMPT}\n</s>\n\n")
    
    with open(INPUT, encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            messages = entry.get("messages", [])
            
            for msg in messages:
                role = msg["role"]
                content = msg["content"].strip()
                if not content:
                    continue
                    
                if role == "system":
                    out.write(f"<|system|>\n{content}\n</s>\n\n")
                elif role == "user":
                    out.write(f"<|user|>\n{content}\n</s>\n\n")
                elif role == "assistant":
                    out.write(f"<|assistant|>\n{content}\n</s>\n\n")
            
            out.write("\n")
            count += 1

print(f"Converted {count} training examples to continuous text")
print(f"Output: {OUTPUT}")

# Check file size
size = os.path.getsize(OUTPUT)
print(f"File size: {size / 1e6:.1f} MB")
