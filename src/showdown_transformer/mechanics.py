"""Approximate battle arithmetic used as input features.

These are hints for the network, not a damage calculator. EVs and natures are hidden
for the opponent and absent from the dataset, so stats use a middling investment and
speed is a range. The same estimates are used for both players and for both training
and live play.
"""

from functools import lru_cache

from poke_env.data import GenData

DATA = GenData.from_gen(9)
CHART = {(attack.lower(), defend.lower()): value for defend, row in DATA.type_chart.items()
         for attack, value in row.items()}
IMMUNE = {"levitate": "ground", "eartheater": "ground", "flashfire": "fire", "wellbakedbody": "fire",
          "waterabsorb": "water", "stormdrain": "water", "dryskin": "water", "voltabsorb": "electric",
          "lightningrod": "electric", "motordrive": "electric", "sapsipper": "grass"}


@lru_cache(maxsize=4096)
def species_data(name):
    entry = DATA.pokedex.get(name)
    if entry is None:
        return {}
    data = {"types": " ".join(kind.lower() for kind in entry["types"])}
    data.update({"base_" + stat: value for stat, value in entry["baseStats"].items()})
    return data


def real_types(mon):
    return [kind for kind in mon.get("types", "").split() if kind != "notype"]


def effectiveness(attack_type, defender):
    """Type multiplier in {0, .25, .5, 1, 2, 4}, with immunities from a revealed ability or balloon."""
    if IMMUNE.get(defender.get("ability")) == attack_type:
        return 0.0
    if attack_type == "ground" and defender.get("item") == "airballoon":
        return 0.0
    result = 1.0
    for kind in real_types(defender):
        result *= CHART.get((attack_type, kind), 1.0)
    return result


def boosted(stage):
    return (2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)


def stat(mon, name):
    return (2 * mon.get("base_" + name, 0) + 57) * boosted(mon.get(name + "_boost", 0))


def damage(move, attacker, defender):
    """Average damage as a fraction of the defender's full HP. Variable-power moves return 0."""
    power = move.get("base_power", 0)
    if not power or move.get("category") == "status" or not defender:
        return 0.0
    name, kind = move["name"], move.get("move_type")
    physical = move.get("category") == "physical"
    attack = stat(attacker, "def" if name == "bodypress" else "atk" if physical else "spa")
    if name == "foulplay":
        attack = stat(defender, "atk")
    target = "def" if physical or name in ("psyshock", "psystrike", "secretsword") else "spd"
    defence = stat(defender, target)
    item = attacker.get("item")
    modifier = effectiveness(kind, defender) * (1.5 if kind in real_types(attacker) else 1.0)
    if item == "lifeorb":
        modifier *= 1.3
    elif item == ("choiceband" if physical else "choicespecs"):
        modifier *= 1.5
    if physical and attacker.get("status") == "brn" and name != "facade":
        modifier *= 0.5
    if target == "spd" and defender.get("item") == "assaultvest":
        modifier /= 1.5
    health = 2 * defender.get("base_hp", 0) + 162
    return (0.84 * power * attack / defence + 2) * modifier * 0.925 / health


def speed_range(mon, tailwind=False):
    """Slowest (no EVs) and fastest (252 EVs, boosting nature) speed at level 100."""
    base = mon.get("base_spe", 0)
    factor = boosted(mon.get("spe_boost", 0)) * (2 if tailwind else 1)
    factor *= 0.5 if mon.get("status") == "par" else 1
    factor *= 1.5 if mon.get("item") == "choicescarf" else 1
    factor *= 1.5 if mon.get("effect") in ("quarkdrivespe", "protosynthesisspe") else 1
    return (2 * base + 36) * factor, (2 * base + 99) * 1.1 * factor


def chance_faster(first, second):
    """P(first is faster) if each speed is uniform within its range. Trick Room is a separate input."""
    low, high = first
    other_low, other_high = second
    if high <= low or other_high <= other_low:
        return 0.5
    # Average the second speed's cumulative distribution over the first range.
    def integral(x):
        x = min(max(x, other_low), other_high)
        return (x - other_low) ** 2 / (2 * (other_high - other_low))
    area = integral(high) - integral(low) + max(high - max(other_high, low), 0)
    return area / (high - low)
