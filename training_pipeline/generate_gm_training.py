"""
GM Training Data Generator
Generates Pathfinder 1e Game Master training pairs from extracted content.
Converts D&D editions to Pathfinder 1e and creates scenario-based Q&A.
"""

import os
import sys
import json
import re
import random
from pathlib import Path

# D&D to Pathfinder 1e Conversion Reference
CONVERSION_GUIDE = {
    # Ability scores unchanged
    "ability scores": "ability scores are unchanged between D&D 3.5e/5e and Pathfinder 1e",
    # Class mappings
    "barbarian": "Pathfinder 1e Barbarian (unchained variant available)",
    "bard": "Pathfinder 1e Bard",
    "cleric": "Pathfinder 1e Cleric (domains instead of sphere system)",
    "druid": "Pathfinder 1e Druid",
    "fighter": "Pathfinder 1e Fighter (has bonus combat feats and armor training)",
    "monk": "Pathfinder 1e Monk (unchained variant recommended)",
    "paladin": "Pathfinder 1e Paladin (code of conduct is strict)",
    "ranger": "Pathfinder 1e Ranger (favored enemy/terrain unchanged)",
    "rogue": "Pathfinder 1e Rogue (unchained variant has debilitations)",
    "sorcerer": "Pathfinder 1e Sorcerer (bloodline powers)",
    "wizard": "Pathfinder 1e Wizard (arcane school focus)",
    # Key differences
    " feats": "Pathfinder 1e feat system uses Combat feats, Item Creation feats, Metamagic feats",
    "skill points": "Pathfinder 1e uses class skills +3 and cross-class at half rank",
    "action economy": "Pathfinder 1e: Standard, Move, Swift, Immediate, Full-Round, Free actions",
    "concentration": "Pathfinder 1e Concentration = d20 + caster level + ability modifier vs DC 10 + damage taken",
    "touch ac": "Pathfinder 1e Touch AC = 10 + Dex + size + natural armor (no armor/shield)",
    "flatfooted ac": "Pathfinder 1e Flat-footed AC = 10 + size + natural armor + deflection (no Dex)",
    "critical hits": "Pathfinder 1e crits confirmed by roll vs AC, then apply multiplier",
    "initiative": "Pathfinder 1e Initiative = d20 + Dex + feat/trait bonuses",
    # Spell system
    "spell slots": "Pathfinder 1e uses Vancian casting with spell slots per day",
    "metamagic": "Pathfinder 1e metamagic feats increase spell level",
    # Encounter building
    "encounter cr": "Pathfinder 1e CR = APL for average fight, APL+1 for hard, APL+2 for deadly",
    "xp awards": "Pathfinder 1e XP = CR-based table, divided by party size",
}

# Forgotten Realms to Generic Fantasy Conversion
REALMS_CONVERSION = {
    "Waterdeep": "a grand cosmopolitan city with a powerful ruling council and hidden magical protections",
    "Neverwinter": "a rebuilt city known for its healing waters and proximity to dangerous wilderness",
    "Baldur's Gate": "a corrupt port city controlled by merchant guilds and political intrigue",
    "Amn": "a wealthy trading nation with powerful merchant princes and colonial ambitions",
    "Cormyr": "a kingdom with a strong monarchy, dragon heritage, and border conflicts",
    "Thay": "a magocracy ruled by the Red Wizards, where forbidden magic and slavery are law",
    "Icewind Dale": "a frozen frontier region with barbarian tribes and ancient evils beneath the tundra",
    "The Spine of the World": "a treacherous mountain range separating civilization from the frozen north",
    "Elminster": "a legendary archmage and Chosen of Mystra who mentors aspiring magic users",
    "Storm Silverhand": "a Harper leader and powerful warrior-mage who defends the Realms",
    "Mystra": "the goddess of magic who maintains the Weave, the source of all arcane power",
    "Shar": "goddess of darkness, loss, and the Underdark who opposes all light and knowledge",
    "Talos": "god of storms, destruction, and the untamed forces of nature",
    "Bane": "god of tyranny, strife, and hatred who seeks to dominate all mortal souls",
    "Luskan": "a corrupted port city ruled by pirate captains and their hidden wizard masters",
    "Silver Marches": "a frontier region of mountains and forests protected by the Harpers",
    "Dalelands": "a collection of independent farming communities and small lordships",
    "Sembia": "a wealthy but corrupt merchant nation where gold buys everything",
    "Thesk": "a large eastern nation on major trade routes, diverse and cosmopolitan",
    "Rashemen": "a mystical eastern land with powerful hedge witches and spirit magic",
    "Unther": "a fallen empire of human sacrifice and tyrannical god-kings",
    "Mulhorand": "an ancient eastern civilization with divine magic from god-pharaohs",
}


def load_extracted_content(extracted_dir: str) -> dict:
    """Load all extracted text content."""
    content = {"pdfs": [], "srd": [], "prd": [], "texts": []}
    
    # Load PDF extractions
    pdf_dir = os.path.join(extracted_dir, "pdfs")
    if os.path.exists(pdf_dir):
        for f in os.listdir(pdf_dir):
            if f.endswith('.txt'):
                path = os.path.join(pdf_dir, f)
                with open(path, 'r', encoding='utf-8', errors='replace') as fh:
                    content["pdfs"].append({
                        "source": f,
                        "text": fh.read()
                    })
    
    # Load SRD extractions
    srd_dir = os.path.join(extracted_dir, "srd_35e")
    if os.path.exists(srd_dir):
        jsonl_path = os.path.join(srd_dir, "srd_35e.jsonl")
        if os.path.exists(jsonl_path):
            with open(jsonl_path, 'r', encoding='utf-8') as fh:
                for line in fh:
                    data = json.loads(line)
                    if 'text' in data:
                        content["srd"].append(data)
    
    # Load Pathfinder PRD
    prd_dir = os.path.join(extracted_dir, "pathfinder_prd")
    if os.path.exists(prd_dir):
        jsonl_path = os.path.join(prd_dir, "pathfinder_prd.jsonl")
        if os.path.exists(jsonl_path):
            with open(jsonl_path, 'r', encoding='utf-8') as fh:
                for line in fh:
                    data = json.loads(line)
                    if 'text' in data:
                        content["prd"].append(data)
    
    # Load raw text files
    dnd_dir = os.path.join(os.path.dirname(extracted_dir), "..", "dnd training")
    if os.path.exists(dnd_dir):
        for f in os.listdir(dnd_dir):
            if f.endswith('.txt'):
                path = os.path.join(dnd_dir, f)
                with open(path, 'r', encoding='utf-8', errors='replace') as fh:
                    content["texts"].append({
                        "source": f,
                        "text": fh.read()
                    })
    
    return content


def chunk_text(text: str, max_chunk: int = 2000) -> list:
    """Split text into manageable chunks for training pair generation."""
    if len(text) <= max_chunk:
        return [text]
    
    chunks = []
    paragraphs = text.split('\n\n')
    current_chunk = ""
    
    for para in paragraphs:
        if len(current_chunk) + len(para) > max_chunk:
            if current_chunk:
                chunks.append(current_chunk.strip())
            current_chunk = para
        else:
            current_chunk += "\n\n" + para
    
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    
    return chunks


GM_SCENARIOS = [
    {
        "type": "combat_encounter",
        "templates": [
            "A group of {enemies} (CR {cr}) ambushes the party in {location}. Describe the terrain, enemy tactics, and ask for player initiative.",
            "The party encounters {enemies} guarding {objective}. The enemies are {tactic}. How does the party approach this?",
            "During a long rest, {enemies} attack the camp at night. Roll for surprise. {enemies} have {hp} each and use {tactic}.",
        ]
    },
    {
        "type": "social_encounter",
        "templates": [
            "The party enters {location} and is approached by {npc}. {npc} seems {demeanor} and wants to {goal}. How do the players respond?",
            "A {npc_type} named {name} offers the party a quest: {quest}. The reward is {reward}, but there's a hidden complication: {complication}.",
        ]
    },
    {
        "type": "dungeon_exploration",
        "templates": [
            "The party enters a {size} dungeon. The entrance is {entrance}. They can hear {sensory_detail} ahead. What do they do?",
            "In room {room_number}, the party finds {hazard} alongside {treasure}. The room has {feature}. How do they proceed?",
        ]
    },
    {
        "type": "rule_lookup",
        "templates": [
            "Player wants to use {action} in combat. What are the Pathfinder 1e rules for this?",
            "How does {spell} work at {level} level? What are the save DCs and effects?",
            "Player attempts a {skill_check} check. What's the DC and what are the consequences of success/failure?",
        ]
    },
    {
        "type": "worldbuilding",
        "templates": [
            "Describe {location} in the Forgotten Realms. What are the key landmarks, NPCs, and current political situation?",
            "The party arrives in {location} during {event}. What do they see, hear, and smell? Who approaches them?",
        ]
    },
]

# Content pools for scenario generation
ENEMIES = [
    "a band of goblins (1d4+1 CR 1/3 each)", "an ogre (CR 3)", "a young white dragon (CR 6)",
    "a group of bandits led by a veteran fighter (CR 5)", "a pack of worgs (4, CR 1 each)",
    "a minotaur (CR 4)", "a wyvern (CR 6)", "a group of skeleton warriors (6, CR 1 each)",
    "a vampire spawn (CR 5)", "a hill giant (CR 7)", "a manticore (CR 5)",
    "a chimera (CR 7)", "a group of drow elves (4, CR 1 each)", "a displacer beast (CR 5)",
    "an iron golem (CR 13)", "a young blue dragon (CR 9)", "a beholder (CR 13)",
    "a group of orcs (6, CR 1/2 each)", "a troll (CR 5)", "a rust monster (CR 5)",
]

LOCATIONS = [
    "a dense forest clearing", "the ruins of an ancient temple", "a narrow mountain pass",
    "a bustling tavern", "an underground cavern", "a crossroads at midnight",
    "a foggy swamp", "the gates of a walled city", "a crumbling castle courtyard",
    "a crystal cavern deep underground", "a windswept cliff edge", "a abandoned mine shaft",
    "a sacred druid grove", "a merchant's warehouse", "the throne room of a fallen king",
]

NPC_TYPES = [
    "human merchant", "elven ranger", "dwarven blacksmith", "half-orc mercenary",
    "gnome tinkerer", "tiefling warlock", "dragonborn paladin", "halfling rogue",
    "human wizard", "orc shaman", "vampire lord", "celestial messenger",
]

QUESTS = [
    "clear a haunted mine of undead", "escort a noble through dangerous territory",
    "recover a stolen magical artifact", "investigate disappearances in a village",
    "defend a town from an approaching army", "negotiate peace between warring factions",
    "explore an ancient ruin for lost knowledge", "track down a serial killer",
    "break a curse affecting a local lord", "retrieve a relic from a dragon's hoard",
]

HAZARDS = [
    "a trapped chest (CR 2 trap)", "a pit trap (20ft deep, 2d6 falling damage)",
    "a glyph of warding (CR 3 spell trap)", "swinging blade trap (CR 4)",
    "a caged basilisk (CR 5)", "poison gas (Fort DC 15 or 1d6 Con damage)",
    "a mimicked door (CR 4)", "collapsing ceiling (Reflex DC 14 or 4d6 damage)",
    "an alarm spell triggering guards", "a symbols of fear (CR 7)",
]


def generate_combat_scenario(content: dict) -> list:
    """Generate combat encounter training pairs."""
    pairs = []
    
    for _ in range(50):
        enemy = random.choice(ENEMIES)
        location = random.choice(LOCATIONS)
        cr = random.randint(1, 10)
        tactic = random.choice([
            "using cover and ranged attacks", "charging directly at the party",
            "flanking and using sneak attacks", "retreating to draw the party into a trap",
            "using spells to control the battlefield", "focusing fire on the weakest-looking PC",
        ])
        
        prompt = f"As a Pathfinder 1e Game Master, describe this combat encounter and ask for player actions:\n\n{enemy} in {location}. Use {tactic} tactics. What happens as the encounter begins?"
        
        response = f"*The {enemy.split('(')[0].strip()} appears from {location}!*\n\n"
        response += f"**Initiative Round:** Everyone roll initiative! ({tactic} will affect their tactics)\n\n"
        response += f"**Terrain:** {location.capitalize()}. This provides {random.choice(['partial cover', 'concealment', 'difficult terrain', 'high ground', 'no special benefit'])}.\n\n"
        response += f"**Enemy Tactics:** {tactic.capitalize()}. They will {random.choice(['attack the closest target', 'target the spellcaster', 'use the terrain to their advantage', 'try to separate the party'])}.\n\n"
        response += "**What does each player do on their turn?** Remember:\n"
        response += "- You have a Standard action, Move action, and Swift action\n"
        response += "- Full-round attacks sacrifice your move action\n"
        response += "- You can delay to act later in the round\n\n"
        response += "Please state your character's actions for this round."
        
        pairs.append({"messages": [
            {"role": "system", "content": "You are a Pathfinder 1e Game Master."},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response}
        ]})
    
    return pairs


def generate_rule_lookup_pairs(content: dict) -> list:
    """Generate rule lookup training pairs."""
    pairs = []
    
    rules_qa = [
        {
            "q": "How does grappling work in Pathfinder 1e?",
            "a": "**Grapple Rules (Pathfinder 1e):**\n\n1. **Initiate Grapple:** Make a melee attack roll vs enemy's AC. If hit, make a grapple check (d20 + CMB vs CMD).\n2. **Grapple Check:** Both combatants roll CMB checks. Winner maintains grapple.\n3. **While Grappled:** You can: Move (half speed, no 5ft step), Attack (only light weapons or natural attacks, -4 penalty), Cast (concentration check DC = 10 + damage taken + spell level).\n4. **Escape:** Make CMB check vs enemy's CMD, or Escape Artist check.\n5. **Damage:** grapple damage = weapon damage or unarmed strike damage.\n\n**Key:** Size modifiers affect CMB/CMD. Larger creatures have advantage."
        },
        {
            "q": "What's the difference between a standard action and a full-round action?",
            "a": "**Action Economy (Pathfinder 1e):**\n\n- **Full-Round Action:** Takes your entire turn. Examples: Full attack, charge, cast a spell (most), use a skill that takes longer.\n- **Standard Action:** One significant action. Examples: Attack, cast a spell (3rd level or lower), use a skill.\n- **Move Action:** Move up to your speed. Can be split around other actions.\n- **Swift Action:** Quick action (1/turn). Examples: Activate a swift ability, cast a quickened spell.\n- **Immediate Action:** React anytime, even not your turn. Costs your next swift action.\n- **Free Action:** Negligible time. Examples: Drop an item, speak a few words.\n\n**Example Round:** Move 30ft (move action) + Attack (standard action) + speak (free action)."
        },
        {
            "q": "How do I calculate spell DCs in Pathfinder 1e?",
            "a": "**Spell DC Calculation (Pathfinder 1e):**\n\n**DC = 10 + Spell Level + Ability Modifier**\n\n- **Arcane Spells (Wizard/Sorcerer):** DC = 10 + spell level + Int modifier (Wizard) or Cha modifier (Sorcerer)\n- **Divine Spells (Cleric/Druid):** DC = 10 + spell level + Wis modifier\n- **Paladin/Ranger Spells:** DC = 10 + spell level + Cha modifier (Paladin) or Wis modifier (Ranger)\n\n**Example:** A 5th-level Fireball (3rd level spell) from a Wizard with 18 Int (+4 mod): DC = 10 + 3 + 4 = **17**\n\n**Saving Throws:** Target rolls d20 + save bonus vs DC. Fortitude (Con), Reflex (Dex), or Will (Wis) depending on spell."
        },
        {
            "q": "How does the encounter building system work in Pathfinder 1e?",
            "a": "**Encounter Building (Pathfinder 1e):**\n\n1. **Determine party level (APL):** Average of all PC levels.\n2. **Set desired difficulty:**\n   - Easy: APL - 1\n   - Average: APL\n   - Challenging: APL + 1\n   - Hard: APL + 2\n   - Epic: APL + 3 or higher\n3. **Use Encounter Distance table:**\n   - CR = APL: 100% XP\n   - CR = APL - 1: 50% XP\n   - CR = APL + 1: 150% XP\n   - CR = APL + 2: 200% XP\n4. **Adjust for party composition:** More healers = can handle more damage. More casters = more versatile.\n\n**Example:** APL 5 party fighting a CR 7 enemy = Hard encounter (200% XP)."
        },
        {
            "q": "What are the rules for dying and death in Pathfinder 1e?",
            "a": "**Death Rules (Pathfinder 1e):**\n\n1. **Dying:** At 0 HP, you fall unconscious and are dying.\n2. **Stabilize:** Each round, roll d20 + Constitution modifier. DC 10 + damage taken. Success = stable but unconscious. Failure = lose 1 HP.\n3. **Death:** At -1 Constitution, you die.\n4. **Automatic Stabilization:** At negative HP equal to your Con score, you die instantly.\n5. **Raise Dead:** 5th level Cleric spell. Target loses 1 level (or 5000 XP if below level). Requires diamond worth 5000gp.\n6. **Resurrection:** 7th level Cleric spell. No level loss. Diamond worth 10,000gp.\n\n**Optional Rule - Heroic Deaths:** Some GMs allow a final action at -1 HP as a heroic sacrifice."
        },
        {
            "q": "How does stealth work in Pathfinder 1e?",
            "a": "**Stealth Rules (Pathfinder 1e):**\n\n**Check:** d20 + Stealth skill (+ Dex modifier + size modifier + armor penalty)\n\n**Modifiers:**\n- Moving at half speed: +0\n- Running/charging: -20\n- Poor visibility (dim light, fog): +5 to +20\n- Creatures with Spot as class skill: opposed check\n\n**Become Hidden:** Make Stealth check vs opponent's Perception check.\n\n**Stay Hidden:** Remain hidden as long as you don't attack, speak loudly, or make noise.\n\n**Attacking from Stealth:** +2 to hit if unaware, can sneak attack ifrogue.\n\n**Key:** Stealth is opposed by Perception. Both roll, compare results."
        },
        {
            "q": "How do I handle party treasure and loot distribution?",
            "a": "**Treasure Distribution (Pathfinder 1e):**\n\n1. **Use treasure tables by CR:** Core Rulebook has tables for each CR.\n2. **Expected treasure per encounter:**\n   - CR 1: 200gp\n   - CR 5: 1,600gp\n   - CR 10: 9,500gp\n   - CR 15: 45,000gp\n3. **Distribution methods:**\n   - Equal split: Divide gold evenly\n   - Need-based: Give items to who benefits most\n   - Roll-off: Roll d20, highest gets first pick\n4. **Magic items:** Distribute evenly over time. Each PC should get roughly equal value.\n5. **Crafting:** If a PC has Craft Wondrous Item, they can make items at 50% cost.\n\n**Tip:** Don't overstock. A +1 sword should feel special at level 3."
        },
        {
            "q": "What are the conditions in Pathfinder 1e?",
            "a": "**Conditions (Pathfinder 1e):**\n\n- **Blinded:** -2 AC, -4 Perception, lose Dex to AC, 50% miss chance\n- **Confused:** Roll d% each turn: 10% attack self, 25% do nothing, 25% act normally, 25% attack nearest, 15% flee\n- **Cowering:** -2 AC, lose Dex, automatically fails all checks\n- **Dazed:** Cannot act, -2 AC\n- **Deafened:** -4 Perception, 20% chance to fail casting\n- **Frightened:** -2 to all checks, must flee from source\n- **Grappled:** Cannot move, limited attacks, -4 to attacks, cannot cast\n- **Helpless:** Auto-hit, auto-crit, loses Dex\n- **Incorporeal:** 50% vs physical, immune to nonmagic\n- **Nauseated:** Can only take move/standard action\n- **Panicked:** Must flee, -2 to all checks\n- **Paralyzed:** Completely helpless\n- **Staggered:** Can only take move OR standard action\n- **Stunned:** Cannot act, -2 AC, auto-fail checks"
        },
    ]
    
    for qa in rules_qa:
        pairs.append({"messages": [
            {"role": "system", "content": "You are a Pathfinder 1e Game Master and rules expert."},
            {"role": "user", "content": qa["q"]},
            {"role": "assistant", "content": qa["a"]}
        ]})
    
    return pairs


def generate_worldbuilding_pairs(content: dict) -> list:
    """Generate worldbuilding and narrative training pairs."""
    pairs = []
    
    narrative_examples = [
        {
            "q": "Describe the party entering the city of Waterdeep for the first time.",
            "a": "*The massive walls of Waterdeep rise before you, their white stone gleaming in the afternoon sun. The City of Splendors sprawls beyond, a labyrinth of towers, marketplaces, and winding streets that seem to pulse with life.*\n\n*As you pass through the North Gate, a dwarf guard nods at your weapons.* \"Adventurers, are ye? Welcome to Waterdeep. Mind yer manners in the Castle Ward — Lord Neverember's watch keeps the peace, but trouble finds its own way in.\"\n\n*The streets are packed: merchants hawking exotic goods from Amn and Calimshan, a parade of halfling children chasing a escaped goat, and the distant sound of a bard playing a familiar tune from a tavern balcony. The air smells of spiced wine, fresh bread, and something magical — ozone and cinnamon mixed together.*\n\n*You notice three things immediately:*\n1. *A group of City Watch in blue cloaks patrolling in formation*\n2. *A suspicious-looking half-orc watching you from a alley entrance*\n3. *A poster on the wall: \"WANTED: The Grayhand Gang. Reward: 500gp each. Report to City Watch.\"\n\n**What do you do?**"
        },
        {
            "q": "The party is negotiating with a vampire lord in his castle. How does this scene play out?",
            "a": "*The throne room is cold — not from weather, but from the unnatural chill that surrounds Lord Strathos. He sits upon a throne of black iron, his pale face arranged in a smile that doesn't reach his crimson eyes.*\n\n*\"Welcome, mortals,\" he says, his voice smooth as silk. \"I've been expecting you. Please — sit. Wine? It's... vintage.\" He gestures to a decanter on a nearby table. The liquid inside is far too red to be wine.*\n\n**He is charismatic (Cha 22) and will try to:**\n- **Charm person** the most susceptible PC (lowest Will save)\n- **Offer a deal:** \"I know where the artifact is. I'll tell you... for a price.\"\n- **Intimidate:** His two vampire spawn (CR 5 each) flank him silently.\n\n**Hidden mechanics:**\n- DC 20 Sense Motive to detect he's lying about the artifact's location\n- DC 18 Perception to notice the spawn are invisible in mirrors\n- He has **dominate person** prepared and will use it if negotiations fail\n\n**How do the players respond?** Do they accept his terms, attack, or try to outmaneuver him?"
        },
        {
            "q": "Create a random encounter table for a forest region in the Forgotten Realms.",
            "a": "**Forest Encounter Table (d20)**\n\n| Roll | Encounter | CR | Notes |\n|------|-----------|----|----|\n| 1 | 1d4 wolves | 1 | May be tamed with Handle Animal DC 15 |\n| 2 | Treant (sleeping) | 9 | Wakes if disturbed, hostile if trees cut |\n| 3 | Band of goblins (2d4) | 1/3 each | Flee if >50% killed |\n| 4 | Unicorn | 3 | Friendly to good-aligned PCs |\n| 5 | Green hag | 5 | May offer bargains, always tricks |\n| 6 | Owlbear | 4 | Aggressive, attacks on sight |\n| 7 | Dryad and 2d4 satyrs | 4 | Won't leave grove, offer riddles |\n| 8 | 1d3 rust monsters | 5 | Attracted to metal, not hostile |\n| 9 | Wood woad | 3 | Guards ancient forest site |\n| 10 | 2d4 stirges | 1/2 each | Swarm behavior, -4 to grapple |\n| 11 | Blink dog | 2 | Teleports, may lead to treasure |\n| 12 | Assassin vine | 4 | Stationary, ambush predator |\n| 13 | Hill giant | 7 | Extorting food from locals |\n| 14 | Phase spider | 4 | Ethereal ambush, +4 to surprise |\n| 15 | Green dragon (young) | 6 | Intelligent, may parley |\n| 16 | Mites and koalemts | 1/3 | Mischievous, steal small items |\n| 17 | Shambling mound | 6 | Immune to electricity, swallows |\n| 18 | Wyvern | 6 | Nesting, guards treasure |\n| 19 | Roc | 9 | Nesting, can carry off small PCs |\n| 20 | Ancient treant | 15 | Friendly if forest healthy |\n\n**Modifiers:**\n- Add +2 to roll during night\n- Add +1 for dense undergrowth\n- Subtract -2 if near a road or settlement"
        },
    ]
    
    for example in narrative_examples:
        pairs.append({"messages": [
            {"role": "system", "content": "You are a Pathfinder 1e Game Master and expert in the Forgotten Realms."},
            {"role": "user", "content": example["q"]},
            {"role": "assistant", "content": example["a"]}
        ]})
    
    return pairs


def generate_combat_mechanics_pairs() -> list:
    """Generate detailed combat mechanics training pairs."""
    pairs = []
    
    combat_qa = [
        {
            "q": "A fighter wants to use Cleave. Explain the rules.",
            "a": "**Cleave (Pathfinder 1e):**\n\n**Prerequisites:** Str 13+, Power Attack, base attack bonus +1\n\n**Effect:** As a standard action, make a single melee attack at your highest BAB against an adjacent creature. If you deal damage, you can make an additional melee attack (at your highest BAB) against an adjacent creature that is within your reach and adjacent to the previous target.\n\n**Limitations:**\n- You can only make one additional attack per use\n- Each attack is made at your highest BAB (no iterative penalty)\n- Cannot be used with a full attack\n- Cannot Cleave into a creature you already attacked this round\n\n**Example:** Fighter with +6 BAB attacks Goblin A (hits, deals 8 damage). Can now attack Goblin B (also adjacent to Goblin A) at +6 BAB.\n\n**Note:** Great Cleave (BAB +4) allows unlimited additional attacks."
        },
        {
            "q": "How does casting defensively work in combat?",
            "a": "**Casting Defensively (Pathfinder 1e):**\n\n**When:** You can choose to cast defensively instead of making a concentration check when hit.\n\n**How:** Make a concentration check (d20 + caster level + ability modifier) vs DC 15 + (2 x spell level).\n\n**Example:** 5th level Wizard (CL 5, Int +4) casting Fireball (3rd level): DC = 15 + (2 x 3) = 21. Roll d20 + 5 + 4 = d20 + 9. Need 12+ on the die.\n\n**If successful:** You cast the spell without provoking attacks of opportunity.\n**If failed:** The spell is lost, but you don't expend the slot.\n\n**Modifiers to Concentration:**\n- +1 per 3 caster levels (minimum +1)\n- + ability modifier (Int for Wizards, Cha for Sorcerers)\n- +10 if you have the Combat Casting feat\n\n**Tip:** Combat Casting (+4 to concentration checks) is essential for combat casters."
        },
        {
            "q": "Explain flanking and how to get sneak attack damage.",
            "a": "**Flanking (Pathfinder 1e):**\n\n**Definition:** Two or more creatures threaten the same opponent from opposite sides.\n\n**Requirements:**\n1. Both attackers must be adjacent to the target\n2. Attackers must be on opposite sides (not just nearby)\n3. Both must threaten the target (not helpless or incorporeal)\n\n**Benefits:**\n- +2 to melee attack rolls\n- Enables sneak attack for rogues\n\n**Rogue Sneak Attack:**\n- Extra damage: +1d6 per 2 rogue levels (1d6 at 1st, 2d6 at 3rd, etc.)\n- Only when: flanking, target is flat-footed, or target is denied Dex to AC\n- Cannot sneak attack: constructs, oozes, plants, undead, incorporeal creatures\n- **Skirmisher:** If moving more than 5ft, must make Acrobatics check (DC = 10 + target's BAB) to flank\n\n**Tip:** Positioning is key. Use the grid to set up flanking."
        },
    ]
    
    for qa in combat_qa:
        pairs.append({"messages": [
            {"role": "system", "content": "You are a Pathfinder 1e Game Master and rules expert."},
            {"role": "user", "content": qa["q"]},
            {"role": "assistant", "content": qa["a"]}
        ]})
    
    return pairs


def generate_all_training_data(content: dict, output_dir: str) -> dict:
    """Generate all GM training data."""
    os.makedirs(output_dir, exist_ok=True)
    
    all_pairs = []
    
    # 1. Rule lookup pairs
    print("Generating rule lookup pairs...")
    rule_pairs = generate_rule_lookup_pairs(content)
    all_pairs.extend(rule_pairs)
    print(f"  -> {len(rule_pairs)} rule pairs")
    
    # 2. Combat mechanics pairs
    print("Generating combat mechanics pairs...")
    combat_pairs = generate_combat_mechanics_pairs()
    all_pairs.extend(combat_pairs)
    print(f"  -> {len(combat_pairs)} combat pairs")
    
    # 3. Combat encounter scenarios
    print("Generating combat encounter scenarios...")
    encounter_pairs = generate_combat_scenario(content)
    all_pairs.extend(encounter_pairs)
    print(f"  -> {len(encounter_pairs)} encounter pairs")
    
    # 4. Worldbuilding/narrative pairs
    print("Generating worldbuilding pairs...")
    world_pairs = generate_worldbuilding_pairs(content)
    all_pairs.extend(world_pairs)
    print(f"  -> {len(world_pairs)} worldbuilding pairs")
    
    # 5. D&D to Pathfinder conversion pairs
    print("Generating D&D-to-Pathfinder conversion pairs...")
    conversion_pairs = generate_conversion_pairs()
    all_pairs.extend(conversion_pairs)
    print(f"  -> {len(conversion_pairs)} conversion pairs")
    
    # Save all GM training data
    output_file = os.path.join(output_dir, "gm_training_data.jsonl")
    with open(output_file, 'w', encoding='utf-8') as f:
        for pair in all_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')
    
    print(f"\nTotal GM training pairs: {len(all_pairs)}")
    print(f"Saved to: {output_file}")
    
    return {"total_pairs": len(all_pairs), "output": output_file}


def generate_conversion_pairs() -> list:
    """Generate D&D to Pathfinder conversion training pairs."""
    pairs = []
    
    conversion_qa = [
        {
            "q": "How do I convert a D&D 3.5e monster to Pathfinder 1e?",
            "a": "**D&D 3.5e to Pathfinder 1e Monster Conversion:**\n\n1. **Keep the same name and type** (Humanoid, Aberration, etc.)\n2. **Adjust ability scores:** Pathfinder uses the same 3d6 system, but some monsters have different arrays.\n3. **Recalculate AC:** Use Pathfinder's touch/flat-footed AC formula.\n4. **Update attack bonuses:** Pathfinder uses CMB/CMD instead of grapple checks.\n5. **Convert feats:** Replace 3.5e feats with Pathfinder equivalents.\n6. **Update skills:** Pathfinder has different skill lists (e.g., Ride is a class skill for rangers).\n7. **Adjust special abilities:** Some 3.5e abilities changed in Pathfinder.\n8. **Recalculate CR:** Pathfinder CR may differ from 3.5e CR.\n\n**Example: Owlbear**\n- 3.5e: CR 4, AC 15, Attack: 2 claws +5 (1d6+3), bite +3 (1d6+1)\n- Pathfinder: CR 4, AC 15, Attack: 2 claws +5 (1d6+3), bite +3 (1d6+1)\n- Changes: Add CMB/CMD, update skill points\n\n**Tip:** Most monsters convert directly. Focus on updating the stat block format."
        },
        {
            "q": "How do I convert a D&D 5e spell to Pathfinder 1e?",
            "a": "**D&D 5e to Pathfinder 1e Spell Conversion:**\n\n**Key Differences:**\n1. **Spell slots:** 5e uses spell slot levels; Pathfinder uses Vancian slots per day\n2. **Concentration:** 5e uses concentration for many spells; Pathfinder uses fixed durations\n3. **Upcasting:** 5e allows upcasting; Pathfinder has separate spell versions\n4. **Rituals:** 5e has ritual casting; Pathfinder has different ritual rules\n\n**Conversion Steps:**\n1. Find the closest Pathfinder equivalent\n2. Adjust spell level (usually 1-2 levels different)\n3. Change concentration to fixed duration if applicable\n4. Adjust damage/healing to Pathfinder scale\n5. Update save DCs to Pathfinder formula\n\n**Example: Healing Word (5e)**\n- 5e: 1st level, 1d4+mod healing, 60ft range, bonus action\n- Pathfinder: **Cure Light Wounds** (1st level Cleric), 1d8+level healing, touch range\n\n**Example: Fireball (5e vs Pathfinder)**\n- 5e: 3rd level, 8d6 damage, Dex save, 120ft\n- Pathfinder: 3rd level Wizard, 8d6 damage, Reflex save, 150ft, 20ft radius\n\n**Note:** Some 5e spells have no direct Pathfinder equivalent. Reskin existing spells."
        },
        {
            "q": "How do I handle the action economy differences between D&D 5e and Pathfinder 1e?",
            "a": "**Action Economy: D&D 5e vs Pathfinder 1e**\n\n**D&D 5e:**\n- Action, Bonus Action, Movement, Reaction\n- Can split movement\n- Opportunity attacks: 1 per round\n\n**Pathfinder 1e:**\n- Standard, Move, Swift, Immediate, Free actions\n- Full-Round actions (e.g., full attack)\n- Can take a 5-foot step instead of move action\n- Opportunity attacks: Any threatening creature\n\n**Key Differences:**\n1. **Full attacks:** In Pathfinder, you can make all attacks at full BAB as a full-round action. In 5e, Extra Attack gives 2 attacks.\n2. **Movement:** Pathfinder move action is fixed speed. 5e allows splitting.\n3. **Swift vs Bonus:** Similar, but Pathfinder swift actions are more limited.\n4. **Immediate actions:** Pathfinder has no 5e equivalent. Can react anytime.\n\n**Converting 5e to Pathfinder:**\n- 5e Bonus Action → Pathfinder Swift Action (usually)\n- 5e Action → Pathfinder Standard Action\n- 5e Movement → Pathfinder Move Action\n- 5e Reaction → Pathfinder Immediate Action (costs next swift)\n\n**Tip:** Pathfinder combat is more tactical. Encourage players to use full attacks and positioning."
        },
        {
            "q": "How do I convert a D&D 5e character to Pathfinder 1e?",
            "a": "**D&D 5e to Pathfinder 1e Character Conversion:**\n\n1. **Ability Scores:** Keep the same scores. Pathfinder uses the same 3d6 system.\n2. **Class:** Find the Pathfinder equivalent (most convert directly)\n3. **Level:** Keep the same level.\n4. **Feats:** 5e gives fewer feats. Pathfinder gives feats every odd level. Add extra feats to match.\n5. **Skills:** Pathfinder has more skills. Distribute skill points appropriately.\n6. **Background:** Convert to a Pathfinder traits (2 traits from your background)\n7. **Equipment:** Most equipment converts directly. Magic items may need adjustment.\n8. **Spells:** Convert spell list to Pathfinder version.\n\n**Example: 5e Fighter Level 5 → Pathfinder Fighter Level 5**\n- 5e: 4 ASIs (at 4, 6, 8, 12 - but level 5 gets 2)\n- Pathfinder: Bonus feats at 1, 2, 4, 6, 8... + 2 fighter bonus feats\n- Add weapon training (Pathfinder feature)\n\n**Key Conversion Notes:**\n- 5e Advantage/Disadvantage → Pathfinder uses +/- modifiers\n- 5e Proficiency bonus → Pathfinder has separate attack/AC bonuses\n- 5e Inspiration → Pathfinder has Hero Points (optional rule)\n\n**Tip:** Start with the character sheet and work backwards."
        },
    ]
    
    for qa in conversion_qa:
        pairs.append({"messages": [
            {"role": "system", "content": "You are a Pathfinder 1e Game Master and D&D edition conversion expert."},
            {"role": "user", "content": qa["q"]},
            {"role": "assistant", "content": qa["a"]}
        ]})
    
    return pairs


if __name__ == "__main__":
    base_dir = r"D:\AI_Bundle\Gemma4 Deckard Original 31b"
    extracted_dir = os.path.join(base_dir, "training_pipeline", "extracted")
    output_dir = os.path.join(base_dir, "training_pipeline", "output")
    
    print("=" * 80)
    print("GM Training Data Generator")
    print("=" * 80)
    
    content = load_extracted_content(extracted_dir)
    print(f"\nLoaded content:")
    print(f"  PDFs: {len(content['pdfs'])} files")
    print(f"  SRD: {len(content['srd'])} pages")
    print(f"  PRD: {len(content['prd'])} pages")
    print(f"  Texts: {len(content['texts'])} files")
    
    results = generate_all_training_data(content, output_dir)
    print(f"\nDone! Generated {results['total_pairs']} GM training pairs.")
