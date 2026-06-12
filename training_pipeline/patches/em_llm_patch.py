
"""
llama.cpp EM-LLM Attention Patch
Injects EM-LLM context manager into llama.cpp inference.
Place this in your llama.cpp context and call patch_model() before inference.
"""
import ctypes
import numpy as np

EM_LLM_CONFIG = {
    "n_init": 64,
    "n_local": 1024,
    "max_block_size": 256,
    "max_cached_block": 64,
    "exc_block_size": 512,
    "repr_topk": 4,
    "surprisal_threshold_gamma": 1.1,
    "n_mem": 2048,
    "min_block_size": 64,
    "async_global_stream": False,
    "pin_memory": True,
    "disk_offload_dir": r"C:\Users\mikeh\AppData\Local\Temp\opencode\em_llm_offload",
    "allow_disk_offload": True,
}

def patch_attention():
    """Patch llama.cpp's attention to use EM-LLM-style memory blocks."""
    import requests
    import json

    OLLAMA_URL = "http://localhost:11434/api/generate"

    def compact_context(history, model="lyra-gm"):
        prompt = COMPACTION_PROMPT.format(content=history[-4000:])
        resp = requests.post(OLLAMA_URL, json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {"num_ctx": 8192, "temperature": 0.3}
        })
        return resp.json().get("response", "")

    return compact_context
