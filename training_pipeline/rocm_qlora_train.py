import sys, os, json, glob
os.environ["PYTHONUTF8"] = "1"
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
os.environ["HSA_ENABLE_SDMA"] = "0"
os.environ["TORCH_BLAS_PREFER_HIPBLASLT"] = "1"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(os.environ.get("TEMP", "."), "torchinductor_cache")

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

MODEL_PATH = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
DATA_PATH = r"D:\AI_Bundle\Gemma4 Deckard Original 31b\training_pipeline\output\unified_chat_training.jsonl"
OUTPUT_DIR = r"D:\AI_Bundle\Gemma4 Deckard Original 31b\training_pipeline\output\lora_adapter"

set_seed(42)

def find_latest_checkpoint(output_dir):
    checkpoints = sorted(glob.glob(os.path.join(output_dir, "checkpoint-*")))
    if checkpoints:
        return checkpoints[-1]
    return None

if __name__ == "__main__":
    # === QUANTIZATION ===
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    # === LOAD MODEL ===
    print("Loading Gemma4 31B in 4-bit...")
    sys.stdout.flush()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.float16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    )

    if "vision_tower" in model.model._modules:
        print("Removing vision tower...")
        del model.model._modules["vision_tower"]

    model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=16, lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.config.use_cache = False

    mem = torch.cuda.memory_allocated(0) / 1024**3
    print(f"GPU memory after load: {mem:.2f}GB")
    sys.stdout.flush()

    # === LOAD TOKENIZER ===
    print("Loading tokenizer...")
    sys.stdout.flush()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.chat_template = "{{ bos_token }}[SYS]{{ messages[0]['content'] }}[/SYS]\n{% for message in messages[1:] %}{% if message['role'] == 'user' %}[INST]{{ message['content'] }}[/INST]\n{% elif message['role'] == 'assistant' %}{{ message['content'] }}{{ eos_token }}\n{% endif %}{% endfor %}"

    # === LOAD DATASET ===
    print("Loading dataset...")
    sys.stdout.flush()
    raw_data = []
    with open(DATA_PATH, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                raw_data.append(json.loads(line))
    print(f"Loaded {len(raw_data)} examples")
    sys.stdout.flush()

    dataset = Dataset.from_list(raw_data)
    ex = dataset[0]
    text = tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
    print("Formatted example:")
    print(repr(text[:500]))
    sys.stdout.flush()

    tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
    print(f"Token count: {len(tokens)}")
    sys.stdout.flush()

    dataset = dataset.train_test_split(test_size=0.01, seed=42)
    train_data = dataset["train"]
    eval_data = dataset["test"]
    print(f"Train: {len(train_data)}, Eval: {len(eval_data)}")
    sys.stdout.flush()

    # === TRAINING ARGS ===
    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=3,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        eval_steps=100,
        save_steps=100,
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=0,
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none",
        gradient_checkpointing=True,
        eval_strategy="steps",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        ddp_find_unused_parameters=False,
        max_length=2048,
        dataset_num_proc=0,
    )

    # === TRAINER ===
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=eval_data,
        processing_class=tokenizer,
        formatting_func=lambda ex: tokenizer.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False),
    )

    # === AUTO-RESUME FROM LATEST CHECKPOINT ===
    latest_checkpoint = find_latest_checkpoint(OUTPUT_DIR)
    if latest_checkpoint:
        print(f"Resuming from checkpoint: {latest_checkpoint}")
        sys.stdout.flush()
        trainer.train(resume_from_checkpoint=latest_checkpoint)
    else:
        print("Starting training from scratch...")
        sys.stdout.flush()
        trainer.train()

    # === SAVE FINAL ===
    print("Saving LoRA adapter...")
    sys.stdout.flush()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"LoRA adapter saved to {OUTPUT_DIR}")
    print("TRAINING COMPLETE!")
