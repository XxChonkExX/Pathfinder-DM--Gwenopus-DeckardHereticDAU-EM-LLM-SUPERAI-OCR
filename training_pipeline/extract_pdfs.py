"""
PDF Text Extraction Pipeline
Extracts text from D&D/Pathfinder rulebook PDFs for training data.
Uses PyMuPDF for reliable text extraction with layout preservation.
"""

import os
import sys
import json
import re
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    print("ERROR: PyMuPDF not installed. Run: pip install pymupdf")
    sys.exit(1)


def clean_extracted_text(text: str) -> str:
    """Clean extracted PDF text while preserving structure."""
    # Remove excessive whitespace but preserve paragraph breaks
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove page headers/footers patterns
    text = re.sub(r'(?m)^\d+\s*$', '', text)  # Standalone page numbers
    text = re.sub(r'(?m)^©.*$', '', text)  # Copyright lines
    return text.strip()


def extract_pdf(pdf_path: str, output_dir: str) -> dict:
    """Extract text from a single PDF file."""
    doc = fitz.open(pdf_path)
    filename = Path(pdf_path).stem
    
    all_text = []
    metadata = {
        "filename": Path(pdf_path).name,
        "pages": len(doc),
        "title": doc.metadata.get("title", filename),
        "author": doc.metadata.get("author", "Unknown"),
    }
    
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text")
        if text.strip():
            all_text.append({
                "page": page_num + 1,
                "text": clean_extracted_text(text)
            })
    
    doc.close()
    
    # Save as JSONL
    output_file = os.path.join(output_dir, f"{filename}.jsonl")
    with open(output_file, 'w', encoding='utf-8') as f:
        for page_data in all_text:
            f.write(json.dumps(page_data, ensure_ascii=False) + '\n')
    
    # Also save full text as single file
    full_text_file = os.path.join(output_dir, f"{filename}.txt")
    with open(full_text_file, 'w', encoding='utf-8') as f:
        f.write('\n\n'.join(p['text'] for p in all_text))
    
    metadata["extracted_pages"] = len(all_text)
    metadata["output_jsonl"] = output_file
    metadata["output_txt"] = full_text_file
    
    return metadata


def extract_all_pdfs(pdf_dir: str, output_dir: str) -> list:
    """Extract text from all PDFs in a directory."""
    os.makedirs(output_dir, exist_ok=True)
    
    pdf_files = []
    for root, dirs, files in os.walk(pdf_dir):
        for f in files:
            if f.lower().endswith('.pdf'):
                pdf_files.append(os.path.join(root, f))
    
    print(f"Found {len(pdf_files)} PDF files to process")
    
    results = []
    for i, pdf_path in enumerate(sorted(pdf_files), 1):
        print(f"[{i}/{len(pdf_files)}] Processing: {Path(pdf_path).name}")
        try:
            metadata = extract_pdf(pdf_path, output_dir)
            results.append(metadata)
            print(f"  -> {metadata['extracted_pages']} pages extracted")
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"filename": Path(pdf_path).name, "error": str(e)})
    
    # Save extraction manifest
    manifest_path = os.path.join(output_dir, "pdf_manifest.json")
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\nExtraction complete. Manifest saved to {manifest_path}")
    return results


if __name__ == "__main__":
    base_dir = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
    pdf_dir = os.path.join(base_dir, "dnd training")
    output_dir = os.path.join(base_dir, "training_pipeline", "extracted", "pdfs")
    
    results = extract_all_pdfs(pdf_dir, output_dir)
    
    # Summary
    successful = [r for r in results if 'error' not in r]
    failed = [r for r in results if 'error' in r]
    print(f"\nSummary: {len(successful)} successful, {len(failed)} failed")
    if failed:
        print("Failed files:")
        for f in failed:
            print(f"  - {f['filename']}: {f['error']}")
