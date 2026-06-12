"""
Main Pipeline Runner
Automates the entire training data preparation and fine-tuning process.
Run this script to execute all steps in sequence.
"""

import os
import sys
import subprocess
import time
from pathlib import Path


BASE_DIR = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))


def run_step(name: str, script: str) -> bool:
    """Run a pipeline step and report status."""
    print("\n" + "=" * 80)
    print(f"STEP: {name}")
    print("=" * 80)
    
    script_path = os.path.join(PIPELINE_DIR, script)
    if not os.path.exists(script_path):
        print(f"ERROR: Script not found: {script_path}")
        return False
    
    start_time = time.time()
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            cwd=PIPELINE_DIR,
            capture_output=False,
            text=True,
            timeout=3600,  # 1 hour timeout per step
        )
        
        elapsed = time.time() - start_time
        
        if result.returncode == 0:
            print(f"\n[PASS] {name} completed in {elapsed:.1f}s")
            return True
        else:
            print(f"\n[FAIL] {name} failed with return code {result.returncode}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"\n[TIMEOUT] {name} timed out after 1 hour")
        return False
    except Exception as e:
        print(f"\n[ERROR] {name}: {e}")
        return False


def main():
    """Run the complete training pipeline."""
    print("=" * 80)
    print("GEMMA 4 PATHFINDER 1E GAME MASTER - TRAINING PIPELINE")
    print("=" * 80)
    print(f"Base directory: {BASE_DIR}")
    print(f"Pipeline directory: {PIPELINE_DIR}")
    print()
    
    steps = [
        ("Extract PDF Text", "extract_pdfs.py"),
        ("Extract HTML/XHTML Text", "extract_html.py"),
        ("Convert Parquet to JSONL", "convert_parquet.py"),
        ("Generate GM Training Pairs", "generate_gm_training.py"),
        ("Merge All Datasets", "prepare_all.py"),
    ]
    
    results = {}
    
    for name, script in steps:
        success = run_step(name, script)
        results[name] = success
        
        if not success:
            print(f"\nStep '{name}' failed. Continuing with remaining steps...")
    
    # Summary
    print("\n" + "=" * 80)
    print("PIPELINE SUMMARY")
    print("=" * 80)
    
    for name, success in results.items():
        status = "PASS" if success else "FAIL"
        print(f"  [{status}] {name}")
    
    passed = sum(1 for v in results.values() if v)
    total = len(results)
    
    print(f"\n  {passed}/{total} steps completed successfully")
    
    if passed == total:
        print("\n" + "=" * 80)
        print("ALL DATA PREPARATION COMPLETE")
        print("=" * 80)
        print("\nReady to train! Run:")
        print(f"  python train_qlora.py")
        print("\nOr create Ollama model from existing GGUF:")
        print(f"  ollama create pathfinder-gm -f Modelfile")
    else:
        print("\nSome steps failed. Check errors above and re-run.")
    
    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
