"""
Fine-Tuning Script for Gemma 4 31B - Pathfinder 1e Game Master
Manual training loop for AMD RX 7900 XTX via DirectML
"""

import os
import sys
import torch

if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = None

import torch_directml
DML_DEVICE = torch_directml.device()

print("=" * 80)
print(f"Python: {sys.version}")
print(f"PyTorch: {torch.__version__}")
print(f"DirectML device: {DML_DEVICE}")
print("=" * 80)

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gemma4github root
BASE_DIR = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"  # original location fallback
MODEL_DIR = os.path.join(PROJECT_ROOT, "model") if os.path.exists(os.path.join(PROJECT_ROOT, "model")) else BASE_DIR
DATA_DIR = os.path.join(BASE_DIR, "training_pipeline", "output")
OUTPUT_DIR = os.path.join(BASE_DIR, "training_pipeline", "trained_model")

MAX_SEQ_LENGTH = 8192
LORA_R = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.05
NUM_EPOCHS = 3
LEARNING_RATE = 1e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8


def load_model():
    print("\nLoading Gemma 4 31B in 4-bit QLoRA on DirectML...")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_DIR, trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_config,
        device_map={"": DML_DEVICE},
        torch_dtype=torch.float16,
        trust_remote_code=True,
        attn_implementation="eager",
    )

    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )

    model = get_peft_model(model, lora_config)
    model = model.to(DML_DEVICE)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    return model, tokenizer


def load_and_prepare_data(tokenizer):
    train_file = os.path.join(DATA_DIR, "unified_chat_training.jsonl")
    print(f"\nLoading training data from {train_file}")
    dataset = load_dataset("json", data_files=train_file, split="train")
    print(f"Loaded {len(dataset)} examples")

    def tokenize_fn(examples):
        texts = []
        for messages in examples["messages"]:
            try:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=False,
                )
            except Exception:
                parts = []
                for msg in messages:
                    r, c = msg["role"], msg["content"]
                    if r == "system":
                        parts.append(f"<turn>system\n{c}<turn|>")
                    elif r == "user":
                        parts.append(f"<turn>user\n{c}<turn|>")
                    elif r == "assistant":
                        parts.append(f"<turn>model\n{c}<turn|>")
                text = "".join(parts)
            texts.append(text)

        tokens = tokenizer(
            texts, truncation=True, padding="max_length",
            max_length=MAX_SEQ_LENGTH, return_tensors=None,
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    dataset = dataset.map(
        tokenize_fn, batched=True,
        remove_columns=dataset.column_names, num_proc=1,
    )
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset


@torch.no_grad()
def estimate_loss(model, dataloader, n_batches=5):
    model.eval()
    losses = []
    for i, batch in enumerate(dataloader):
        if i >= n_batches:
            break
        input_ids = batch["input_ids"].to(DML_DEVICE)
        attention_mask = batch["attention_mask"].to(DML_DEVICE)
        labels = batch["labels"].to(DML_DEVICE)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        losses.append(outputs.loss.item())
        torch_directml.synchronize(DML_DEVICE)
    model.train()
    return sum(losses) / len(losses) if losses else 0


def train():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    model, tokenizer = load_model()
    dataset = load_and_prepare_data(tokenizer)

    dataloader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = (len(dataset) // (BATCH_SIZE * GRAD_ACCUM)) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.03 * total_steps), num_training_steps=total_steps,
    )

    model.train()
    global_step = 0
    accum_loss = 0.0

    print(f"\n{'=' * 80}")
    print(f"TRAINING: {len(dataset)} examples, {NUM_EPOCHS} epochs")
    print(f"Device: {DML_DEVICE} | Effective batch: {BATCH_SIZE * GRAD_ACCUM}")
    print(f"{'=' * 80}")

    for epoch in range(NUM_EPOCHS):
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        epoch_loss = 0.0
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(DML_DEVICE)
            attention_mask = batch["attention_mask"].to(DML_DEVICE)
            labels = batch["labels"].to(DML_DEVICE)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss_val = loss.item()

            loss = loss / GRAD_ACCUM
            loss.backward()

            accum_loss += loss_val
            epoch_loss += loss_val

            if (step + 1) % GRAD_ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % 10 == 0:
                    avg = accum_loss / (global_step * GRAD_ACCUM)
                    pbar.set_postfix({"loss": f"{avg:.4f}", "step": global_step})

            torch_directml.synchronize(DML_DEVICE)

        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"Epoch {epoch+1} complete | avg loss: {avg_epoch_loss:.4f}")

        if epoch < NUM_EPOCHS - 1:
            val_loss = estimate_loss(model, dataloader)
            print(f"  Validation estimate: {val_loss:.4f}")

    print(f"\n{'=' * 80}")
    print("TRAINING COMPLETE")
    print(f"{'=' * 80}")

    lora_path = os.path.join(OUTPUT_DIR, "lora_adapter")
    model.save_pretrained(lora_path)
    tokenizer.save_pretrained(lora_path)
    print(f"LoRA adapter saved: {lora_path}")
    return model, tokenizer


if __name__ == "__main__":
    model, tokenizer = train()
