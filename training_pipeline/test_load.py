import torch, gc, json, os, sys
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model")
if not os.path.exists(os.path.join(MODEL_PATH, "config.json")):
    MODEL_PATH = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"

print("Loading config...")
with open(os.path.join(MODEL_PATH, 'config.json')) as f:
    config = json.load(f)
print("Config OK")

print("Loading tokenizer...")
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("Tokenizer OK")

print("Loading model with explicit config...")
from transformers import AutoModelForCausalLM, AutoConfig
hf_config = AutoConfig.from_pretrained(MODEL_PATH, trust_remote_code=True)
print("Config class:", type(hf_config).__name__)
print("Model type:", hf_config.model_type)

print("Loading model weights...")
try:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, config=hf_config,
        dtype=torch.bfloat16, device_map='cpu',
        trust_remote_code=True, low_cpu_mem_usage=True, use_safetensors=True,
    )
    print("Model loaded successfully!")
    total = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total:,}")
except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()
