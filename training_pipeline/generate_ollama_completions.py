"""
Generate GM Training Completions via Ollama API
Uses the base Gemma 4 model to generate high-quality Pathfinder GM responses,
then packages them as training data for creating a custom GGUF model.
"""

import os
import json
import time
import requests

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "training_data") if os.path.exists(os.path.join(PROJECT_ROOT, "training_data")) else os.path.join(BASE_DIR, "training_pipeline", "output")
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "pathfinder-gm"

GM_SYSTEM_PROMPT = """You are a master Pathfinder 1st Edition Game Master and Forgotten Realms expert. You follow the rules precisely, narrate vividly, and manage combat with strict action economy."""

TRAINING_PROMPTS = [
    {
        "category": "combat_mechanics",
        "prompts": [
            "Explain how attacks of opportunity work in Pathfinder 1e. Give examples.",
            "A fighter with BAB +6 wants to use Cleave against three goblins. Walk through the mechanics step by step.",
            "How does grapple work? Explain the CMB/CMD system and what actions a grappled creature can take.",
            "Explain the difference between a standard action, move action, swift action, immediate action, and full-round action in Pathfinder 1e.",
            "A rogue wants to sneak attack in combat. What conditions allow sneak attack damage?",
            "How does casting defensively work? What is the concentration check DC?",
            "Explain flanking rules. How do two melee characters set up a flank?",
            "A wizard is targeted by an attack of opportunity while casting. What happens?",
            "How does the charge action work? What are the restrictions and benefits?",
            "Explain the coup de grace rules. When can it be used and what are the risks?",
        ]
    },
    {
        "category": "spell_rules",
        "prompts": [
            "How do spell save DCs work in Pathfinder 1e? Show the formula.",
            "Explain the difference between a ray spell, a ranged touch spell, and a Area of Effect spell.",
            "A cleric wants to channel energy. How does it work? What is the DC?",
            "How does spell resistance work? Explain the caster level check.",
            "Explain the components of spellcasting: verbal, somatic, material, focus.",
            "What happens when a spellcaster is grappled? Can they still cast?",
            "How does metamagic work? Explain how it affects spell slot preparation.",
            "Explain the difference between a prepared caster and a spontaneous caster.",
            "How does Concentration work when taking damage?",
            "A sorcerer wants to use Quickened Spell. How does this interact with action economy?",
        ]
    },
    {
        "category": "encounter_design",
        "prompts": [
            "Design a challenging encounter for a party of 4 level-5 characters. Include terrain, enemy tactics, and treasure.",
            "How do you calculate Encounter Rating and XP awards in Pathfinder 1e?",
            "Create a random encounter table for a haunted forest region.",
            "How do you build a balanced dungeon crawl with appropriate difficulty progression?",
            "Design a social encounter with a vampire lord who wants to make a deal with the party.",
            "Create an ambush scenario in a narrow mountain pass. Include environmental hazards.",
            "How do you handle a TPK (Total Party Kill) scenario?",
            "Design a puzzle room in a dungeon that tests both intelligence and courage.",
            "Create a boss fight for level 8 characters that uses lair actions and phases.",
            "How do you handle a party that splits up in a dungeon?",
        ]
    },
    {
        "category": "worldbuilding",
        "prompts": [
            "Describe the city of Waterdeep in the Forgotten Realms. What makes it unique?",
            "What are the Harpers? How do they operate in the Forgotten Realms?",
            "Describe the culture and politics of the Drow in the Underdark.",
            "What is the Spellplague and how did it change the Forgotten Realms?",
            "Describe the differences between the Sword Coast and the interior of Faerun.",
            "Who are the Red Wizards of Thay? What are their goals?",
            "What is the status of magic in the Forgotten Realms after the Second Sundering?",
            "Describe the political structure of Cormyr.",
            "What are the major religions in the Forgotten Realms and their influences?",
            "Describe the Dalelands and their significance in Faerun.",
        ]
    },
    {
        "category": "character_creation",
        "prompts": [
            "Guide me through creating a level 1 Human Fighter in Pathfinder 1e. Include ability scores, skills, feats, and equipment.",
            "Explain the differences between all the core classes in Pathfinder 1e.",
            "How does the point buy system work for ability scores?",
            "What are the best feats for a level 1 wizard?",
            "Explain multiclassing rules in Pathfinder 1e.",
            "How do prestige classes work? Give examples.",
            "What equipment should a level 1 cleric start with?",
            "Explain the difference between martial, composite, and exotic weapons.",
            "How do magic items work? Explain the pricing system.",
            "What are traits and how do they benefit a character?",
        ]
    },
    {
        "category": "dnd_conversion",
        "prompts": [
            "How do I convert a D&D 3.5e character to Pathfinder 1e?",
            "What are the key differences between D&D 5e and Pathfinder 1e combat?",
            "Convert a D&D 5e Fireball spell to Pathfinder 1e rules.",
            "How does the advantage/disadvantage system in D&D 5e translate to Pathfinder 1e?",
            "Convert a D&D 4e encounter power to a Pathfinder 1e ability.",
            "How do I convert D&D 5e bounded accuracy to Pathfinder 1e?",
            "What happens to D&D 3.5e prestige classes in Pathfinder 1e?",
            "Convert a D&D 5e bonus action to a Pathfinder 1e swift action.",
            "How do I handle D&D 5e inspiration in Pathfinder 1e?",
            "Convert the D&D 5e short rest mechanic to Pathfinder 1e.",
        ]
    },
    {
        "category": "gm_advice",
        "prompts": [
            "How do I keep players engaged during long combat encounters?",
            "What techniques make for compelling NPC dialogue?",
            "How do I handle player character death respectfully?",
            "What is the best way to track initiative and conditions?",
            "How do I create meaningful consequences for player choices?",
            "How do I improv when players go off-script?",
            "What are the most common GM mistakes and how to avoid them?",
            "How do I balance difficulty for a mixed-experience group?",
            "How do I describe sensory details to create immersion?",
            "What session zero topics should be covered?",
        ]
    },
]


def generate_completion(prompt: str, system: str = GM_SYSTEM_PROMPT, temperature: float = 0.8) -> str:
    """Generate a completion using Ollama API."""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL_NAME,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": 0.95,
                    "top_k": 40,
                    "num_predict": 2048,
                }
            },
            timeout=120
        )
        if response.status_code == 200:
            return response.json().get("response", "")
        else:
            print(f"  API error {response.status_code}")
            return ""
    except Exception as e:
        print(f"  Request error: {e}")
        return ""


def generate_all_completions():
    """Generate training completions for all prompts."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    all_training_data = []
    total = sum(len(cat["prompts"]) for cat in TRAINING_PROMPTS)
    count = 0
    
    for category in TRAINING_PROMPTS:
        cat_name = category["category"]
        print(f"\n{'='*60}")
        print(f"Category: {cat_name} ({len(category['prompts'])} prompts)")
        print(f"{'='*60}")
        
        for prompt in category["prompts"]:
            count += 1
            print(f"\n[{count}/{total}] Generating: {prompt[:60]}...")
            
            completion = generate_completion(prompt)
            
            if completion:
                training_entry = {
                    "messages": [
                        {"role": "system", "content": f"You are a master Pathfinder 1e Game Master and Forgotten Realms expert. You follow the rules precisely, narrate vividly, and manage combat with strict action economy. Category: {cat_name}"},
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": completion}
                    ]
                }
                all_training_data.append(training_entry)
                print(f"  -> Generated {len(completion)} chars")
            else:
                print(f"  -> FAILED")
            
            time.sleep(0.5)
    
    # Save completions
    output_file = os.path.join(OUTPUT_DIR, "ollama_generated_training.jsonl")
    with open(output_file, 'w', encoding='utf-8') as f:
        for entry in all_training_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')
    
    print(f"\n{'='*60}")
    print(f"Generated {len(all_training_data)} training completions")
    print(f"Saved to: {output_file}")
    print(f"{'='*60}")
    
    return all_training_data


if __name__ == "__main__":
    # Test Ollama connection
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models = r.json().get("models", [])
        model_names = [m["name"] for m in models]
        print(f"Ollama models available: {model_names}")
        
        if not any(MODEL_NAME in m for m in model_names):
            print(f"\nWARNING: Model '{MODEL_NAME}' not found!")
            print("Available models:")
            for m in model_names:
                print(f"  - {m}")
            MODEL_NAME = input(f"\nEnter model name to use: ").strip() or MODEL_NAME
    except Exception as e:
        print(f"ERROR: Cannot connect to Ollama: {e}")
        print("Make sure Ollama is running: ollama serve")
        exit(1)
    
    generate_all_completions()
