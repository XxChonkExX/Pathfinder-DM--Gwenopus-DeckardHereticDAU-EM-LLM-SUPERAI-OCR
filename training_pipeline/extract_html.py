"""
HTML/XHTML Text Extraction Pipeline
Extracts text from D&D 3.5 SRD (236 HTML pages) and Pathfinder PRD (XHTML).
Converts to clean text for training data generation.
"""

import os
import sys
import json
import re
from pathlib import Path

try:
    from bs4 import BeautifulSoup, Comment
except ImportError:
    print("ERROR: beautifulsoup4 not installed. Run: pip install beautifulsoup4 lxml")
    sys.exit(1)


def clean_html_text(text: str) -> str:
    """Clean extracted HTML text while preserving structure."""
    # Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    # Preserve paragraph breaks
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove empty lines at start/end
    text = text.strip()
    return text


def extract_html_file(html_path: str) -> dict:
    """Extract text content from a single HTML file."""
    with open(html_path, 'r', encoding='utf-8', errors='replace') as f:
        content = f.read()
    
    soup = BeautifulSoup(content, 'lxml')
    
    # Remove scripts, styles, comments
    for element in soup(['script', 'style', 'nav', 'footer', 'header']):
        element.decompose()
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()
    
    # Extract title
    title_tag = soup.find('title')
    title = title_tag.get_text(strip=True) if title_tag else Path(html_path).stem
    
    # Try to find main content area
    main_content = None
    for selector in ['main', 'article', '.content', '#content', '.main', '#main', '.srd', '.body']:
        if selector.startswith('.') or selector.startswith('#'):
            main_content = soup.select_one(selector)
        else:
            main_content = soup.find(selector)
        if main_content:
            break
    
    if not main_content:
        main_content = soup.find('body') or soup
    
    # Extract text with structure preservation
    text_parts = []
    for element in main_content.find_all(['h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'p', 'li', 'td', 'th', 'div', 'blockquote']):
        tag = element.name
        text = element.get_text(strip=True)
        if not text:
            continue
        
        if tag.startswith('h'):
            level = int(tag[1])
            prefix = '#' * level
            text_parts.append(f"\n{prefix} {text}\n")
        elif tag == 'li':
            text_parts.append(f"- {text}")
        elif tag == 'blockquote':
            text_parts.append(f"> {text}")
        else:
            text_parts.append(text)
    
    extracted_text = clean_html_text('\n'.join(text_parts))
    
    return {
        "title": title,
        "source_file": Path(html_path).name,
        "text": extracted_text
    }


def extract_srd_directory(srd_dir: str, output_dir: str) -> list:
    """Extract all HTML files from the D&D 3.5 SRD directory."""
    os.makedirs(output_dir, exist_ok=True)
    
    html_files = []
    for root, dirs, files in os.walk(srd_dir):
        for f in files:
            if f.lower().endswith(('.html', '.htm')):
                html_files.append(os.path.join(root, f))
    
    print(f"Found {len(html_files)} HTML files to process")
    
    results = []
    all_text = []
    
    for i, html_path in enumerate(sorted(html_files), 1):
        print(f"[{i}/{len(html_files)}] Processing: {Path(html_path).name}")
        try:
            data = extract_html_file(html_path)
            results.append(data)
            all_text.append(data)
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"source_file": Path(html_path).name, "error": str(e)})
    
    # Save individual extractions as JSONL
    output_jsonl = os.path.join(output_dir, "srd_35e.jsonl")
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for item in all_text:
            if 'text' in item:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # Save combined text
    output_txt = os.path.join(output_dir, "srd_35e_full.txt")
    with open(output_txt, 'w', encoding='utf-8') as f:
        for item in all_text:
            if 'text' in item:
                f.write(f"\n\n{'='*80}\n{item['title']}\n{'='*80}\n\n{item['text']}")
    
    print(f"\nExtracted {len([r for r in results if 'text' in r])} files")
    print(f"JSONL: {output_jsonl}")
    print(f"Full text: {output_txt}")
    
    return results


def extract_pathfinder_prd(prd_dir: str, output_dir: str) -> list:
    """Extract text from Pathfinder PRD XHTML files."""
    os.makedirs(output_dir, exist_ok=True)
    
    xhtml_files = []
    for root, dirs, files in os.walk(prd_dir):
        for f in files:
            if f.lower().endswith(('.xhtml', '.html', '.htm')):
                xhtml_files.append(os.path.join(root, f))
    
    print(f"Found {len(xhtml_files)} XHTML/HTML files in Pathfinder PRD")
    
    results = []
    for i, xhtml_path in enumerate(sorted(xhtml_files), 1):
        print(f"[{i}/{len(xhtml_files)}] Processing: {Path(xhtml_path).name}")
        try:
            data = extract_html_file(xhtml_path)
            results.append(data)
        except Exception as e:
            print(f"  ERROR: {e}")
            results.append({"source_file": Path(xhtml_path).name, "error": str(e)})
    
    # Save as JSONL
    output_jsonl = os.path.join(output_dir, "pathfinder_prd.jsonl")
    with open(output_jsonl, 'w', encoding='utf-8') as f:
        for item in results:
            if 'text' in item:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
    
    # Save combined text
    output_txt = os.path.join(output_dir, "pathfinder_prd_full.txt")
    with open(output_txt, 'w', encoding='utf-8') as f:
        for item in results:
            if 'text' in item:
                f.write(f"\n\n{'='*80}\n{item['title']}\n{'='*80}\n\n{item['text']}")
    
    print(f"\nExtracted {len([r for r in results if 'text' in r])} files")
    return results


if __name__ == "__main__":
    base_dir = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
    output_base = os.path.join(base_dir, "training_pipeline", "extracted")
    
    # Extract D&D 3.5 SRD
    srd_dir = os.path.join(base_dir, "sovelior_sage_srd_dungeonsdragons3.5")
    print("=" * 80)
    print("Extracting D&D 3.5 SRD (Sovelior Sage)")
    print("=" * 80)
    extract_srd_directory(srd_dir, os.path.join(output_base, "srd_35e"))
    
    # Extract Pathfinder PRD
    prd_dir = os.path.join(base_dir, "dnd training", "PathfinderPRDv4")
    print("\n" + "=" * 80)
    print("Extracting Pathfinder PRD")
    print("=" * 80)
    extract_pathfinder_prd(prd_dir, os.path.join(output_base, "pathfinder_prd"))
