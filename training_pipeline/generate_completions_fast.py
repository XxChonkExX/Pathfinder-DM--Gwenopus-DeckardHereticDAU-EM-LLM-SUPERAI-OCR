"""Generate GM completions via Ollama API with streaming."""
import os, json, time, requests
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "training_data")
MODEL = "lyra-gm-yarn"

PROMPTS = {
    "combat_mechanics": [
        "Explain attacks of opportunity in Pathfinder 1e with examples.",
        "Walk through a fighter using Cleave against three goblins step by step.",
        "How does grapple work? Explain CMB/CMD and grappled creature actions.",
        "Explain standard, move, swift, immediate, and full-round actions.",
        "What conditions allow sneak attack damage for a rogue?",
        "How does casting defensively work? What is the concentration check DC?",
        "Explain flanking rules and how two characters set up a flank.",
        "How does the charge action work? Restrictions and benefits?",
        "Explain coup de grace rules.",
        "How does total defense work in combat?",
    ],
    "spell_rules": [
        "How do spell save DCs work? Show the formula.",
        "Explain ray vs ranged touch vs AoE spells.",
        "How does channel energy work for clerics?",
        "How does spell resistance work? Caster level check.",
        "Explain spell components: verbal, somatic, material, focus.",
        "What happens when a caster is grappled?",
        "How does metamagic affect spell slot preparation?",
        "Prepared vs spontaneous casters explained.",
        "Concentration checks when taking damage.",
        "How does Quickened Spell interact with action economy?",
    ],
    "encounter_design": [
        "Design a challenging encounter for 4 level-5 characters with terrain and tactics.",
        "How to calculate CR and XP awards in Pathfinder 1e.",
        "Create a random encounter table for a haunted forest.",
        "How to build a balanced dungeon crawl.",
        "Design a social encounter with a vampire lord.",
        "Create an ambush in a mountain pass with hazards.",
        "How to handle a TPK scenario.",
        "Design a puzzle room that tests intelligence and courage.",
        "Create a boss fight for level 8 with phases.",
        "How to handle a split party in a dungeon.",
    ],
    "worldbuilding": [
        "Describe Waterdeep in the Forgotten Realms.",
        "What are the Harpers and how do they operate?",
        "Describe Drow culture in the Underdark.",
        "What is the Spellplague?",
        "Sword Coast vs interior of Faerun.",
        "Who are the Red Wizards of Thay?",
        "Magic after the Second Sundering.",
        "Political structure of Cormyr.",
        "Major religions in the Forgotten Realms.",
        "The Dalelands and their significance.",
    ],
    "dnd_conversion": [
        "Convert a D&D 3.5e character to Pathfinder 1e.",
        "Key differences between D&D 5e and Pathfinder 1e combat.",
        "Convert Fireball from 5e to Pathfinder 1e.",
        "Advantage/disadvantage to Pathfinder modifiers.",
        "Convert 4e encounter powers to Pathfinder 1e.",
        "5e bounded accuracy to Pathfinder 1e AC/BAB.",
        "3.5e prestige classes in Pathfinder 1e.",
        "5e bonus action to Pathfinder swift action.",
        "5e inspiration to Pathfinder Hero Points.",
        "5e short rest to Pathfinder rest rules.",
    ],
    "gm_advice": [
        "How to keep players engaged in long combats.",
        "Techniques for compelling NPC dialogue.",
        "Handling player character death respectfully.",
        "Best way to track initiative and conditions.",
        "Creating meaningful consequences for choices.",
        "Improvising when players go off-script.",
        "Most common GM mistakes and how to avoid them.",
        "Balancing difficulty for mixed-experience groups.",
        "Describing sensory details for immersion.",
        "Session zero topics to cover.",
    ],
}

def generate(prompt, timeout=300):
    try:
        r = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": MODEL, "prompt": prompt, "stream": False,
                  "options": {"temperature": 0.8, "num_predict": 1500}},
            timeout=timeout
        )
        if r.status_code == 200:
            return r.json().get("response", "")
    except Exception as e:
        print(f"  Error: {e}")
    return ""

all_data = []
total = sum(len(v) for v in PROMPTS.values())
count = 0

for cat, prompts in PROMPTS.items():
    print(f"\n=== {cat} ===")
    for p in prompts:
        count += 1
        print(f"[{count}/{total}] {p[:50]}...")
        completion = generate(p)
        if completion:
            all_data.append({"messages": [
                {"role": "system", "content": f"You are a Pathfinder 1e Game Master expert. Category: {cat}"},
                {"role": "user", "content": p},
                {"role": "assistant", "content": completion}
            ]})
            print(f"  OK ({len(completion)} chars)")
        else:
            print(f"  FAILED")
        time.sleep(1)

out = os.path.join(OUTPUT_DIR, "ollama_generated_training.jsonl")
with open(out, 'w', encoding='utf-8') as f:
    for d in all_data:
        f.write(json.dumps(d, ensure_ascii=False) + '\n')
print(f"\nDone: {len(all_data)}/{total} completions saved to {out}")
