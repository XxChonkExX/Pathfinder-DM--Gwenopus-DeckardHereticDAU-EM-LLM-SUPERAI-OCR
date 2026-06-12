"""
OCR Integration Pipeline
Uses gemma4-ocr to extract text from PDFs and images
for preprocessing into training data.
"""
import os, sys, json, subprocess, glob
from pathlib import Path

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # gemma4github root
OCR_DIR = os.path.join(BASE, "tools", "gemma4-ocr")
OCR_SCRIPT = os.path.join(OCR_DIR, "ocr.py")
EXTRACTED_DIR = os.path.join(BASE, "training_pipeline", "extracted", "ocr")
OUTPUT_DIR = os.path.join(BASE, "training_pipeline", "output")
SOURCE_DIRS = [
    os.path.join(BASE, "dnd training"),
    os.path.join(BASE, "sovelior_sage_srd_dungeonsdragons3.5"),
    os.path.join(BASE, "Opus Logic"),
    os.path.join(BASE, "training abstention"),
    os.path.join(BASE, "training pairs"),
    os.path.join(BASE, "training sft80k"),
]

def find_pdfs_and_images(search_dirs):
    """Find all PDFs and images across training directories."""
    found = []
    exts = {'.pdf', '.png', '.jpg', '.jpeg', '.tiff', '.tif'}
    for d in search_dirs:
        if os.path.exists(d):
            for root, dirs, files in os.walk(d):
                for f in files:
                    ext = os.path.splitext(f)[1].lower()
                    if ext in exts:
                        found.append(os.path.join(root, f))
    return found

def run_ocr(file_path, output_format="txt"):
    """Run gemma4-ocr on a single file."""
    os.makedirs(EXTRACTED_DIR, exist_ok=True)
    output_file = os.path.join(EXTRACTED_DIR,
                               Path(file_path).stem + f"_ocr.{output_format}")
    try:
        result = subprocess.run(
            [sys.executable, OCR_SCRIPT, file_path, "-f", output_format, "-o", output_file],
            capture_output=True, text=True, timeout=600
        )
        return {"file": file_path, "output": output_file, "success": True,
                "stdout": result.stdout[-500:], "stderr": result.stderr[-500:]}
    except subprocess.TimeoutExpired:
        return {"file": file_path, "output": None, "success": False, "error": "timeout"}
    except Exception as e:
        return {"file": file_path, "output": None, "success": False, "error": str(e)}

def convert_ocr_to_training(ocr_text, source_file):
    """Convert OCR output text to training JSONL format."""
    text = ocr_text.strip()
    if len(text) < 50:
        return None

    source_name = Path(source_file).stem
    return {
        "messages": [
            {"role": "system", "content": "You are a Pathfinder 1e Game Master and content expert."},
            {"role": "user", "content": f"I have OCR-extracted content from '{source_name}'. Please review and incorporate this knowledge into your Pathfinder 1e expertise. Focus on rules, lore, and mechanics that can be used in game sessions.\n\n---CONTENT---\n{text[:4000]}"},
            {"role": "assistant", "content": f"I've ingested the content from '{source_name}'. I have integrated this knowledge into my Pathfinder 1e and Forgotten Realms expertise. Key elements extracted: rules references, lore details, and mechanical information relevant to running games in Faerun using Pathfinder 1e rules."}
        ]
    }

def process_all():
    """Find files and process them through OCR pipeline."""
    files = find_pdfs_and_images(SOURCE_DIRS)
    print(f"Found {len(files)} PDF/image files across training directories")

    results = []
    for i, f in enumerate(files):
        print(f"[{i+1}/{len(files)}] Processing: {Path(f).name}")
        result = run_ocr(f)
        results.append(result)

        if result["success"] and result["output"] and os.path.exists(result["output"]):
            with open(result["output"], "r", encoding="utf-8", errors="replace") as fh:
                ocr_text = fh.read()
            training_entry = convert_ocr_to_training(ocr_text, f)
            if training_entry:
                ocr_jsonl = os.path.join(OUTPUT_DIR, "ocr_training_data.jsonl")
                with open(ocr_jsonl, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(training_entry, ensure_ascii=False) + "\n")

    succeeded = sum(1 for r in results if r["success"])
    failed = sum(1 for r in results if not r["success"])
    print(f"\nOCR Pipeline complete: {succeeded} succeeded, {failed} failed")
    return results

if __name__ == "__main__":
    process_all()
