"""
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
