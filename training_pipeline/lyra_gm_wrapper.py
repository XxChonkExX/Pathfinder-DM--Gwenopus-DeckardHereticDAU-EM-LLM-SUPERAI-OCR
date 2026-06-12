#!/usr/bin/env python3
"""
Lyra GM - Pathfinder 1e Game Master with RLM/Infinite Context
Ollama wrapper with context compaction, EM-LLM integration, and OCR support.
Usage: python lyra_gm_wrapper.py [--model lyra-gm]
"""
import json, sys, os, re, time, subprocess
from pathlib import Path

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gemma4github root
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
                parts.append(f"<turn>system\n{c}<turn|>")
            elif r == "user":
                parts.append(f"<turn>user\n{c}<turn|>")
            elif r == "assistant":
                parts.append(f"<turn>model\n{c}<turn|>")
        parts.append(f"<turn>user\n{user_input}<turn|>")
        return "\n".join(parts)

    def _check_for_summary(self, response):
        match = re.search(r'"== Story So Far =="
(.*?)(?:

|\Z)', response, re.DOTALL)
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
    print("Type 'exit' to quit\n")

    session_active = True
    while session_active:
        try:
            user = input("\n> ").strip()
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
                print(f"--- Summary {i} ---\n{s}\n")
        elif user.startswith("/ocr ") and len(user) > 5:
            ocr_path = user[5:].strip()
            ocr_script = os.path.join(BASE, "tools", "gemma4-ocr", "ocr.py")
            ocr_result = subprocess.run(
                [sys.executable, ocr_script, ocr_path, "-f", "txt"],
                capture_output=True, text=True, timeout=600
            )
            ocr_text = ocr_result.stdout.strip()
            if ocr_text:
                response = gm.send_message(f"[OCR CONTENT INGESTED]\n{ocr_text[:3000]}\n\nPlease incorporate this content. Add any relevant mechanical data to the session state.")
                print(f"\n{gm.model}: {response[:500]}")
            else:
                print("OCR produced no output. Check file path.")
        else:
            response = gm.send_message(user)
            print(f"\n{gm.model}: {response[:500]}")
            if len(response) > 500:
                print(f"... ({len(response)} total chars)")

if __name__ == "__main__":
    main()
