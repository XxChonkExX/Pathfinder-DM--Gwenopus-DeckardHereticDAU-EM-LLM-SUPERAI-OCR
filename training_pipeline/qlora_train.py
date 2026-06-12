"""
QLoRA Fine-Tuning for Gemma 4 31B (Pathfinder 1e GM)
CPU-based training using bitsandbytes 4-bit + peft LoRA
"""
import os, sys, json, gc, glob, time, math, argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
    set_seed, Trainer, TrainingArguments, DataCollatorForSeq2Seq
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType
from datasets import load_dataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gemma4github root
BASE_DIR = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"  # original location fallback
MODEL_DIR = os.path.join(PROJECT_ROOT, "model") if os.path.exists(os.path.join(PROJECT_ROOT, "model")) else BASE_DIR
DATA_DIR = os.path.join(PROJECT_ROOT, "training_data") if os.path.exists(os.path.join(PROJECT_ROOT, "training_data")) else os.path.join(BASE_DIR, "training_pipeline", "output")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "training_pipeline", "output", "trained_model")
GGUF_CONVERTER = os.path.join(PROJECT_ROOT, "llama.cpp", "convert_lora_to_gguf.py")

# Hyperparameters
MAX_SEQ_LENGTH = 1024
LORA_R = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.05
NUM_EPOCHS = 1
LEARNING_RATE = 2e-4
BATCH_SIZE = 1
GRAD_ACCUM = 8
WARMUP_STEPS = 50
SAVE_STEPS = 100
EVAL_STEPS = 200
LOGGING_STEPS = 10
MAX_TRAIN_SAMPLES = 5000
DATASET_NAME = "unified_chat_training.jsonl"


def load_model_4bit():
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        quantization_config=bnb_config,
        device_map="cpu",
        torch_dtype=torch.float32,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_config = LoraConfig(
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")
    return model, tokenizer


def load_and_prepare_data(tokenizer):
    train_file = os.path.join(DATA_DIR, DATASET_NAME)
    print(f"Loading data from {train_file}")
    dataset = load_dataset("json", data_files=train_file, split="train")
    if MAX_TRAIN_SAMPLES and len(dataset) > MAX_TRAIN_SAMPLES:
        dataset = dataset.select(range(MAX_TRAIN_SAMPLES))
        print(f"Limited to {MAX_TRAIN_SAMPLES} examples")
    print(f"Total examples: {len(dataset)}")

    def tokenize_fn(examples):
        texts = []
        for messages in examples["messages"]:
            try:
                text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            except:
                parts = []
                for msg in messages:
                    r, c = msg.get("role", "user"), msg.get("content", "")
                    if r == "system":
                        parts.append(f"<turn>system\n{c}<turn|>")
                    elif r == "user":
                        parts.append(f"<turn>user\n{c}<turn|>")
                    elif r == "assistant":
                        parts.append(f"<turn>model\n{c}<turn|>")
                text = "".join(parts)
            texts.append(text)
        tokens = tokenizer(texts, truncation=True, padding="max_length", max_length=MAX_SEQ_LENGTH, return_tensors=None)
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    dataset = dataset.map(tokenize_fn, batched=True, remove_columns=dataset.column_names, num_proc=1)
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return dataset


def train():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    model, tokenizer = load_model_4bit()
    dataset = load_and_prepare_data(tokenizer)

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        warmup_steps=WARMUP_STEPS,
        learning_rate=LEARNING_RATE,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        eval_steps=EVAL_STEPS,
        save_total_limit=3,
        prediction_loss_only=True,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        group_by_length=False,
        ddp_find_unused_parameters=False,
        report_to=None,
    )
    data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    trainer.train()
    lora_path = os.path.join(OUTPUT_DIR, "lora_adapter_final")
    model.save_pretrained(lora_path)
    tokenizer.save_pretrained(lora_path)
    print(f"LoRA saved to {lora_path}")
    return model, tokenizer


if __name__ == "__main__":
    train()
