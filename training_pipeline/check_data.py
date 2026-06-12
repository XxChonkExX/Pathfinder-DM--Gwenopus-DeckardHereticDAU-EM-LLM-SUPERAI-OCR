import os
from datasets import load_dataset
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_file = os.path.join(PROJECT_ROOT, "training_data", "unified_chat_training.jsonl")
if not os.path.exists(data_file):
    data_file = os.path.join(os.path.dirname(PROJECT_ROOT), "AI_Bundle", "Gemma4 Deckard Original 31b", "training_pipeline", "output", "unified_chat_training.jsonl")
ds = load_dataset("json", data_files=data_file, split="train")
print(f"Rows: {len(ds)}")
print(f"Keys: {list(ds[0].keys())}")
print(f"Messages: {len(ds[0]['messages'])}")
roles = [m["role"] for m in ds[0]["messages"]]
print(f"Roles: {roles}")
print(f"Sample system: {ds[0]['messages'][0]['content'][:100]}")
print(f"Sample user: {ds[0]['messages'][1]['content'][:100]}")
print(f"Sample assistant: {ds[0]['messages'][2]['content'][:100]}")
