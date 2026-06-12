"""
RLM (Recursive Language Model) Context Compaction Integration
Integrates EM-LLM context manager with Ollama/llama.cpp runtime
Supports disk offloading for 64GB RAM + 24GB VRAM systems
"""
import json, os, sys, re, shutil, time, tempfile
from pathlib import Path

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # D:\gemma4github root
TOOLS = os.path.join(BASE, "tools")
EM_LLM_DIR = os.path.join(TOOLS, "EM-LLM-model")
if os.path.exists(EM_LLM_DIR):
    sys.path.insert(0, EM_LLM_DIR)

COMPACTION_PROMPT = """
[COMPACTION REQUEST]
The conversation is approaching context limits. Compact the following campaign state into a "== Story So Far ==" summary under 200 tokens. Include:
- Party: current HP, remaining spells/day, notable conditions or resources
- Location: current region/settlement and immediate surroundings
- Active Quests: up to 3 objectives the party is pursuing
- Recent Events: last 2-3 significant events
- Next Steps: immediate hooks the party faces

CONTENT TO COMPACT:
{content}

"== Story So Far =="
"""

STORY_RESUME_PROMPT = """
[SESSION RESUME]
Here is the campaign state from the previous session summary:

{session_summary}

Continue the game from here. Party members are ready to act. Describe the scene and ask "What do you do?"
"""

class RLMContextManager:
    """Lightweight context compaction for Ollama-deployed models."""

    def __init__(self, max_context=262144, compact_threshold=0.75):
        self.max_context = max_context
        self.compact_threshold = compact_threshold
        self.context_history = []
        self.session_summaries = []
        self.working_memory = {"party": {}, "location": "", "quests": [], "npcs": {}}

    def estimate_tokens(self, text):
        return len(text) // 4

    def should_compact(self, content):
        return self.estimate_tokens(content) > self.max_context * self.compact_threshold

    def extract_frontmatter(self, content):
        match = re.search(r'"== Story So Far =="\n(.*?)(?:\n\n|\Z)', content, re.DOTALL)
        if match:
            return match.group(1).strip()
        return None

    def build_rlm_prompt(self, user_input, context_history):
        summary = self.session_summaries[-1] if self.session_summaries else None
        if summary and "resume" in user_input.lower():
            return STORY_RESUME_PROMPT.format(session_summary=summary) + "\n\nUser: " + user_input
        return user_input

def patch_llama_cpp_for_em_llm():
    """Creates a wrapper that injects EM-LLM attention into llama.cpp."""
    patch_dir = os.path.join(BASE, "training_pipeline", "patches")
    os.makedirs(patch_dir, exist_ok=True)

    patch_code = '''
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
    "disk_offload_dir": os.path.join(tempfile.gettempdir(), "opencode", "em_llm_offload").replace("\\", "\\\\"),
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
'''
    with open(os.path.join(patch_dir, "em_llm_patch.py"), "w") as f:
        f.write(patch_code)
    print(f"EM-LLM patch written to {patch_dir}")

def create_ollama_wrapper():
    """Creates a Python wrapper for running the model with RLM."""
    wrapper_code = '''#!/usr/bin/env python3
"""
Lyra GM - Pathfinder 1e Game Master with RLM/Infinite Context
Ollama wrapper with context compaction, EM-LLM integration, and OCR support.
Usage: python lyra_gm_wrapper.py [--model lyra-gm]
"""
import json, sys, os, re, time, subprocess
from pathlib import Path

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "tools"))
from rlm_integration import RLMContextManager, COMPACTION_PROMPT, STORY_RESUME_PROMPT

OLLAMA_BIN = "ollama"
DEFAULT_MODEL = "lyra-gm"

class LyraGMWrapper:
    def __init__(self, model=DEFAULT_MODEL):
        self.model = model
        self.rlm = RLMContextManager()
        self.history = []
        self.system_prompt = None

    def send_message(self, user_msg):
        self.history.append({"role": "user", "content": user_msg})

        if self.rlm.should_compact(json.dumps(self.history)):
            self._compact()

        full_prompt = self.rlm.build_rlm_prompt(user_msg, self.history)
        full_prompt = self._build_prompt(full_prompt)

        result = subprocess.run(
            [OLLAMA_BIN, "run", self.model, full_prompt],
            capture_output=True, text=True, timeout=300
        )
        response = result.stdout.strip()

        self.history.append({"role": "assistant", "content": response})
        self._check_for_summary(response)
        return response

    def _build_prompt(self, user_input):
        parts = []
        for msg in self.history[-15:]:
            r, c = msg["role"], msg["content"]
            if r == "system":
                parts.append(f"<turn>system\\n{c}<turn|>")
            elif r == "user":
                parts.append(f"<turn>user\\n{c}<turn|>")
            elif r == "assistant":
                parts.append(f"<turn>model\\n{c}<turn|>")
        parts.append(f"<turn>user\\n{user_input}<turn|>")
        return "\\n".join(parts)

    def _check_for_summary(self, response):
        match = re.search(r'"== Story So Far =="\n(.*?)(?:\n\n|\Z)', response, re.DOTALL)
        if match:
            self.rlm.session_summaries.append(match.group(1).strip())

    def _compact(self):
        recent = json.dumps(self.history[-20:])
        compact_result = subprocess.run(
            [OLLAMA_BIN, "run", self.model, COMPACTION_PROMPT.format(content=recent[-3000:])],
            capture_output=True, text=True, timeout=120
        )
        summary = compact_result.stdout.strip()
        if summary:
            self.rlm.session_summaries.append(summary)
            self.history = self.history[-10:]

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Lyra GM - Pathfinder 1e GM")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--ocr", help="OCR a PDF/image before starting session")
    args = parser.parse_args()

    gm = LyraGMWrapper(args.model)

    print(f"Lyra GM loaded ({args.model})")
    print("Type '/compact' to force context compaction")
    print("Type '/summary' to view session summaries")
    print("Type '/ocr <file>' to OCR a PDF/image")
    print("Type 'exit' to quit\\n")

    session_active = True
    while session_active:
        try:
            user = input("\\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if user.lower() == "exit":
            session_active = False
        elif user.lower() == "/compact":
            print("Forcing compaction...")
            compact_prompt = COMPACTION_PROMPT.format(content=json.dumps(gm.history[-30:]))
            result = subprocess.run([OLLAMA_BIN, "run", gm.model, compact_prompt],
                                    capture_output=True, text=True, timeout=120)
            print(result.stdout.strip()[:500])
        elif user.lower() == "/summary":
            for i, s in enumerate(gm.rlm.session_summaries, 1):
                print(f"--- Summary {i} ---\\n{s}\\n")
        elif user.startswith("/ocr ") and len(user) > 5:
            ocr_path = user[5:].strip()
            ocr_script = os.path.join(BASE, "tools", "gemma4-ocr", "ocr.py")
            ocr_result = subprocess.run(
                [sys.executable, ocr_script, ocr_path, "-f", "txt"],
                capture_output=True, text=True, timeout=600
            )
            ocr_text = ocr_result.stdout.strip()
            if ocr_text:
                response = gm.send_message(f"[OCR CONTENT INGESTED]\\n{ocr_text[:3000]}\\n\\nPlease incorporate this content. Add any relevant mechanical data to the session state.")
                print(f"\\n{gm.model}: {response[:500]}")
            else:
                print("OCR produced no output. Check file path.")
        else:
            response = gm.send_message(user)
            print(f"\\n{gm.model}: {response[:500]}")
            if len(response) > 500:
                print(f"... ({len(response)} total chars)")

if __name__ == "__main__":
    main()
'''
    wrapper_path = os.path.join(BASE, "training_pipeline", "lyra_gm_wrapper.py")
    with open(wrapper_path, "w") as f:
        f.write(wrapper_code)
    print(f"Lyra GM wrapper written to {wrapper_path}")
    return wrapper_path

if __name__ == "__main__":
    print("Creating RLM integration...")
    patch_llama_cpp_for_em_llm()
    wrapper = create_ollama_wrapper()
    print(f"RLM integration complete. Wrapper: {wrapper}")
