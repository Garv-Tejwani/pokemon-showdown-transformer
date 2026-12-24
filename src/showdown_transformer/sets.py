"""Guess hidden opponent sets from current high-Elo Gen 9 OU priors, given what is already revealed.

By default `SetGuesser` loads 2026 Gen 9 OU priors (`data/sets_2026_gen9ou.json`) built from
public Smogon Chaos usage statistics, Smogon Strategy Dex archetypes, and public Showdown
high-Elo replays.
EV spreads and natures use role-filtered 2026 Smogon Chaos spreads when available, falling back
to role heuristics (see `spread`) and adjusting for observed turn-order speed bounds.
"""

import gzip
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from poke_env.data import GenData

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / "data/sets_2026_gen9ou.json"
DATA = GenData.from_gen(9)
SETUP = {"swordsdance", "nastyplot", "dragondance", "quiverdance", "bellydrum", "shellsmash", "tidyup", "agility"}
BULKY_SETUP = {"calmmind", "bulkup", "irondefense", "curse", "coil", "cosmicpower", "acidarmor"}
OFFENSIVE = {"choiceband", "choicespecs", "choicescarf", "lifeorb", "boosterenergy", "focussash", "expertbelt"}
CHOICE_ITEMS = {"choiceband", "choicespecs", "choicescarf"}
SELF_REVEALING = {"boosterenergy", "airballoon", "toxicorb", "flameorb"}
SLOW_TR_MOVES = {"trickroom", "gyroball", "chillyreception", "teleport"}
SLOW_TR_SPECIES = {
    "slowking", "slowkinggalar", "slowbro", "slowbrogalar", "torkoal", "hatterene",
    "ursaluna", "ursalunabloodmoon", "cresselia", "amoonguss", "glastrier", "calyrexice",
}
NO_LIFE_ORB_ABILITIES = {"magicguard", "sheerforce"}
ITEM_DISRUPTION_MOVES = {"trick", "switcheroo", "knockoff", "thief", "covet", "corrosivegas", "incinerate"}
SPEED_IGNORED_MOVES = {"struggle", "copycat", "sleeptalk", "assist", "metronome"}
FORM_ALIASES = {
    "ogerponwellspringtera": "ogerponwellspring",
    "ogerponhearthflametera": "ogerponhearthflame",
    "ogerponcornerstonetera": "ogerponcornerstone",
    "ogerpontealtera": "ogerpon",
    "terapagosterastal": "terapagos",
    "terapagosstellar": "terapagos",
    "palafinhero": "palafin",
    "mimikyubusted": "mimikyu",
    "eiscuenoice": "eiscue",
    "morpekohangry": "morpeko",
    "miniormeteor": "minior",
    "gastrodoneast": "gastrodon",
    "sinistchamasterpiece": "sinistcha",
    "mausholdfour": "maushold",
    "polteageistantique": "polteageist",
    "dudunsparcethreesegment": "dudunsparce",
    "tatsugiridroopy": "tatsugiri",
    "tatsugiristretchy": "tatsugiri",
}
MIXED_DEF_DROP_NATURES = {"naive", "hasty", "lonely", "mild", "rash", "naughty", "lax", "gentle"}


def _clean_id(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower()) if value else ""


def _normalize_form(name):
    cleaned = _clean_id(name)
    return FORM_ALIASES.get(cleaned, cleaned)


def _load_json_auto(path):
    p = Path(path)
    with open(p, "rb") as raw:
        magic = raw.read(2)
    if magic == b"\x1f\x8b":
        with gzip.open(p, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    with open(p, "r", encoding="utf-8") as stream:
        return json.load(stream)


@lru_cache(maxsize=1)
def _load_chaos_spreads():
    """Lazily load 2026 Smogon Chaos EV spreads table from `data/sets_2026_gen9ou.json` if present."""
    if not PATH.exists():
        return {}
    try:
        payload = _load_json_auto(PATH)
    except (OSError, ValueError, KeyError):
        return {}
    out = {}
    for sp, entry in payload.get("chaos", {}).items():
        spreads = []
        for row in entry.get("spreads", ()):
            if len(row) == 3 and row[1] in NATURES and len(row[2]) == 6:
                spreads.append((float(row[0]), str(row[1]), tuple(int(v) for v in row[2])))
        if spreads:
            out[sp] = spreads
    return out


def _boost_factor(stage):
    return (2 + stage) / 2 if stage >= 0 else 2 / (2 - stage)


@dataclass
class OpponentClues:
    """Observed battle clues for one opposing Pokémon, used to filter sets and speed spreads."""

    excluded_items: set = field(default_factory=set)
    excluded_abilities: set = field(default_factory=set)
    min_speed: float | None = None
    max_speed: float | None = None
    moves_since_switch: set = field(default_factory=set)
    seen_on_field: bool = False

    def record_switch_in(self):
        self.seen_on_field = True
        self.moves_since_switch.clear()

    def record_move(self, move_name):
        move = _clean_id(move_name)
        if not move or move in SPEED_IGNORED_MOVES:
            return
        self.seen_on_field = True
        self.moves_since_switch.add(move)
        if len(self.moves_since_switch) >= 2:
            self.excluded_items.update(CHOICE_ITEMS)

    def record_hazard_damage(self):
        self.excluded_items.add("heavydutyboots")

    def record_no_leftovers(self):
        self.excluded_items.add("leftovers")

    def record_no_life_orb(self, ability=None):
        if _clean_id(ability) not in NO_LIFE_ORB_ABILITIES:
            self.excluded_items.add("lifeorb")

    def record_item_disrupted(self):
        """Item was swapped or knocked off, so prior item exclusions no longer apply."""
        self.excluded_items.clear()

    def record_speed_bound(self, our_effective_speed, opp_moved_first, trick_room=False, opp_speed_factor=1.0):
        """Update item-adjusted raw speed bounds (`raw_spe * (1.5 if scarf else 1.0)`) from turn order."""
        if our_effective_speed <= 0 or opp_speed_factor <= 0:
            return
        opp_faster = (not opp_moved_first) if trick_room else opp_moved_first
        bound = float(our_effective_speed) / float(opp_speed_factor)
        if opp_faster:
            if self.max_speed is not None and bound > self.max_speed + 2.0:
                return  # Ignore noisy/tie contradiction (e.g. hidden weather speed or speed tie)
            self.min_speed = bound if self.min_speed is None else max(self.min_speed, bound)
        else:
            if self.min_speed is not None and bound < self.min_speed - 2.0:
                return
            self.max_speed = bound if self.max_speed is None else min(self.max_speed, bound)

    def effective_excluded_items(self, unknown_item=True):
        excluded = set(self.excluded_items)
        if self.seen_on_field and unknown_item:
            excluded.update(SELF_REVEALING)
        return excluded


class ClueTracker:
    """Tracks observed opponent clues across a battle from views and/or Showdown protocol logs."""

    def __init__(self):
        self.clues = {}  # species_id -> OpponentClues
        self._active_opp = None
        self._turn_events = {}
        self._last_opp_active = None
        self._last_opp_hp = None
        self._last_turn = -1
        self._replaced_hazard = None
        self._replacement_turns = 0
        self._hazards_set = set()
        self._hazards_removed = set()

    @property
    def hazard_loop(self):
        """A hazard repeatedly placed and cleared in the same matchup."""
        return self._replaced_hazard if self._replacement_turns >= 3 else None

    def _track_hazards(self, parts, opp_role):
        # Use actual side effects, not move names. A blocked Spin, a miss or a
        # second layer of Spikes without removal must not penalize placement.
        tag = parts[1]
        if tag in ("switch", "drag", "replace"):
            self._replacement_turns = 0
            self._hazards_set.clear()
            self._hazards_removed.clear()
        elif tag in ("-sidestart", "-sideend") and len(parts) >= 4 and parts[2][:2] == opp_role:
            hazard = _clean_id(parts[3].removeprefix("move: "))
            if hazard in ("spikes", "toxicspikes", "stealthrock", "stickyweb"):
                target = self._hazards_set if tag == "-sidestart" else self._hazards_removed
                target.add(hazard)
        elif tag == "upkeep":
            repeated = self._hazards_set & self._hazards_removed
            hazard = next(iter(repeated)) if len(repeated) == 1 else None
            if not hazard or hazard != self._replaced_hazard:
                self._replacement_turns = 0
            self._replaced_hazard = hazard
            if hazard:
                self._replacement_turns += 1
            self._hazards_set.clear()
            self._hazards_removed.clear()

    def for_pokemon(self, species, base_species=None):
        key = _clean_id(species) or _clean_id(base_species)
        if key not in self.clues:
            if base_species and _clean_id(base_species) in self.clues:
                return self.clues[_clean_id(base_species)]
            self.clues[key] = OpponentClues()
        return self.clues[key]

    def get(self, species, base_species=None):
        key = _clean_id(species)
        if key in self.clues:
            return self.clues[key]
        base = _clean_id(base_species)
        if base in self.clues:
            return self.clues[base]
        return None

    def update_from_view(self, view):
        """Lightweight view-only clue extraction when raw protocol logs are unavailable."""
        for mon in view.opponent_team.values():
            clue = self.for_pokemon(mon.species, mon.base_species)
            clue.seen_on_field = True
        opp = view.opponent_active_pokemon
        if opp is None:
            return
        opp_key = _clean_id(opp.species)
        clue = self.for_pokemon(opp.species, opp.base_species)
        if opp_key != self._last_opp_active:
            clue.record_switch_in()
            self._last_opp_active = opp_key
            self._last_opp_hp = opp.current_hp_fraction
        elif view.turn != self._last_turn:
            # Stayed in across a turn boundary while damaged and no revealed leftovers.
            if (
                self._last_opp_hp is not None
                and 0.0 < self._last_opp_hp < 1.0
                and 0.0 < opp.current_hp_fraction < 1.0
                and opp.current_hp_fraction <= self._last_opp_hp + 1e-6
                and opp.item == "unknown_item"
            ):
                clue.record_no_leftovers()
            self._last_opp_hp = opp.current_hp_fraction
        self._last_turn = view.turn

    def update_from_logs(self, lines, our_role, view=None):
        """Parse Showdown protocol lines from one step to extract exact item & speed clues."""
        opp_role = "p2" if our_role == "p1" else "p1"
        turn_moves = []  # [(role, species_key, move_id)]
        opp_healed_leftovers = False
        opp_switched_in_this_block = False
        opp_damaged_us_attack = None
        opp_life_orb_recoil = False
        opp_damaged_at_eot = False
        trick_room_active = False
        if view is not None:
            trick_room_active = any(kind.name == "TRICK_ROOM" for kind in view.fields)

        def ident_species(parts, idx=3):
            if len(parts) > idx and parts[idx]:
                return _clean_id(parts[idx].split(",")[0])
            return None

        for raw in lines:
            parts = raw.split("|")
            if len(parts) < 2:
                continue
            tag = parts[1]
            self._track_hazards(parts, opp_role)
            if tag in ("switch", "drag", "replace") and len(parts) > 3:
                role = parts[2][:2]
                species = ident_species(parts, 3)
                if role == opp_role and species:
                    self._active_opp = species
                    self.for_pokemon(species).record_switch_in()
                    opp_switched_in_this_block = True
            elif tag == "move" and len(parts) > 3:
                role = parts[2][:2]
                move = _clean_id(parts[3])
                if role == opp_role and self._active_opp:
                    clue = self.for_pokemon(self._active_opp)
                    clue.record_move(move)
                    turn_moves.append((role, self._active_opp, move))
                    entry = DATA.moves.get(move, {})
                    if entry.get("category") in ("Physical", "Special"):
                        opp_damaged_us_attack = (self._active_opp, move)
                elif role == our_role:
                    turn_moves.append((role, None, move))
                if move in ITEM_DISRUPTION_MOVES and self._active_opp:
                    self.for_pokemon(self._active_opp).record_item_disrupted()
            elif tag == "-damage" and len(parts) > 3:
                role = parts[2][:2]
                reason = " ".join(parts[4:])
                if role == opp_role and self._active_opp:
                    clue = self.for_pokemon(self._active_opp)
                    if "[from] Stealth Rock" in reason or "[from] Spikes" in reason:
                        clue.record_hazard_damage()
                    if "[from] item: Life Orb" in reason:
                        opp_life_orb_recoil = True
                    if "/" in parts[3]:
                        hp_str = parts[3].split()[0]
                        now, most = hp_str.split("/")
                        opp_damaged_at_eot = 0 < int(now) < int(most)
            elif tag == "-heal" and len(parts) > 3:
                role = parts[2][:2]
                reason = " ".join(parts[4:])
                if role == opp_role and "[from] item: Leftovers" in reason:
                    opp_healed_leftovers = True
            elif tag == "-enditem" and len(parts) > 3:
                role = parts[2][:2]
                if role == opp_role and self._active_opp:
                    self.for_pokemon(self._active_opp).record_item_disrupted()
            elif tag == "-item" and len(parts) > 4:
                role = parts[2][:2]
                reason = " ".join(parts[4:])
                if role == opp_role and self._active_opp and ("[from] move: Trick" in reason or "[from] move: Switcheroo" in reason):
                    self.for_pokemon(self._active_opp).record_item_disrupted()
            elif tag == "-fieldstart" and len(parts) > 2 and "Trick Room" in parts[2]:
                trick_room_active = True
            elif tag == "-fieldend" and len(parts) > 2 and "Trick Room" in parts[2]:
                trick_room_active = False

        # Life Orb elimination: opponent landed a damaging attack without recoil.
        if opp_damaged_us_attack and not opp_life_orb_recoil:
            species, _ = opp_damaged_us_attack
            ability = None
            if view is not None and view.opponent_active_pokemon is not None:
                ability = view.opponent_active_pokemon.ability
            self.for_pokemon(species).record_no_life_orb(ability)

        # Leftovers elimination: active opponent ended turn damaged with no Leftovers heal.
        if (
            self._active_opp
            and not opp_healed_leftovers
            and not opp_switched_in_this_block
            and view is not None
            and view.opponent_active_pokemon is not None
        ):
            opp_mon = view.opponent_active_pokemon
            if (
                opp_mon.item == "unknown_item"
                and (opp_damaged_at_eot or 0.0 < opp_mon.current_hp_fraction < 1.0)
                and not opp_mon.fainted
            ):
                self.for_pokemon(self._active_opp).record_no_leftovers()

        # Turn-order speed inference when both sides used equal-priority moves.
        if len(turn_moves) >= 2 and view is not None and view.last_request:
            first, second = turn_moves[0], turn_moves[1]
            if first[0] != second[0]:
                m1 = DATA.moves.get(first[2], {})
                m2 = DATA.moves.get(second[2], {})
                if m1.get("priority", 0) == m2.get("priority", 0) and first[2] not in SPEED_IGNORED_MOVES and second[2] not in SPEED_IGNORED_MOVES:
                    opp_moved_first = first[0] == opp_role
                    opp_species = first[1] if opp_moved_first else second[1]
                    our_spe = _our_effective_speed_from_view(view)
                    opp_factor = _opp_non_item_speed_factor(view)
                    if our_spe and opp_species and opp_factor:
                        self.for_pokemon(opp_species).record_speed_bound(
                            our_spe, opp_moved_first, trick_room=trick_room_active, opp_speed_factor=opp_factor
                        )


def _our_effective_speed_from_view(view):
    if not view.last_request or "side" not in view.last_request:
        return None
    active_entry = next((p for p in view.last_request["side"]["pokemon"] if p.get("active")), None)
    if active_entry is None or "stats" not in active_entry:
        return None
    spe = float(active_entry["stats"]["spe"])
    mon = view.active_pokemon
    if mon is None:
        return spe
    spe *= _boost_factor(mon.boosts.get("spe", 0))
    if _clean_id(active_entry.get("item")) == "choicescarf":
        spe *= 1.5
    if mon.status is not None and mon.status.name == "PAR":
        spe *= 0.5
    if any(k.name == "TAILWIND" for k in view.side_conditions):
        spe *= 2.0
    effects = {_clean_id(e.name) for e in mon.effects}
    if effects & {"protosynthesisspe", "quarkdrivespe"}:
        spe *= 1.5
    return spe


def _opp_non_item_speed_factor(view):
    mon = view.opponent_active_pokemon
    if mon is None:
        return None
    factor = _boost_factor(mon.boosts.get("spe", 0))
    if mon.status is not None and mon.status.name == "PAR":
        factor *= 0.5
    if any(k.name == "TAILWIND" for k in view.opponent_side_conditions):
        factor *= 2.0
    effects = {_clean_id(e.name) for e in mon.effects}
    if effects & {"protosynthesisspe", "quarkdrivespe"}:
        factor *= 1.5
    # Weather speed abilities (if revealed)
    weather_names = {w.name for w in view.weather}
    ab = _clean_id(mon.ability)
    if (ab == "swiftswim" and "RAINDANCE" in weather_names) or (ab == "chlorophyll" and "SUNNYDAY" in weather_names) or (
        ab == "sandrush" and "SANDSTORM" in weather_names
    ) or (ab == "slushrush" and ("SNOWSCAPE" in weather_names or "HAIL" in weather_names)):
        factor *= 2.0
    return factor


@lru_cache(maxsize=1024)
def speed_bounds(species, level=100):
    """Return (min_raw_0iv, neutral_0ev_31iv, max_raw_31iv) unboosted speed for `species`."""
    entry = DATA.pokedex.get(species)
    if entry is None:
        return 1, 200, 999
    base = entry["baseStats"]["spe"]
    min_raw = (((2 * base + 0) * level // 100) + 5) * 9 // 10
    neutral_0ev = ((2 * base + 31) * level // 100) + 5
    max_raw = (((2 * base + 31 + 63) * level // 100) + 5) * 11 // 10
    return min_raw, neutral_0ev, max_raw


def _adjust_spread_for_speed(species, nature, evs, strong, attacker, item, clues):
    """Adjust `(nature, evs)` to satisfy observed `clues.min_speed` / `clues.max_speed` if feasible."""
    mult = 1.5 if item == "choicescarf" else 1.0
    req_min = (clues.min_speed / mult) if clues.min_speed is not None else None
    req_max = (clues.max_speed / mult) if clues.max_speed is not None else None
    evs = list(evs)

    def current_spe(nat, vec):
        return stats(species, nat, vec)["spe"]

    def shift_ev(vec, src_order, dst_idx, delta):
        taken = 0
        for idx in src_order:
            if taken >= delta:
                break
            give = min(vec[idx], delta - taken)
            vec[idx] -= give
            taken += give
        vec[dst_idx] = min(252, vec[dst_idx] + taken)

    if req_min is not None and current_spe(nature, evs) < req_min - 0.5:
        # Step 1: raise Speed EVs up to 252 while keeping nature (or moving off -Spe nature).
        if NATURES[nature][1] == "spe":
            nature = ("adamant" if strong == "physical" else "modest") if attacker else (
                "impish" if nature == "relaxed" else "careful" if nature == "sassy" else nature
            )
        if current_spe(nature, evs) < req_min - 0.5:
            need = 252 - evs[5]
            if need > 0:
                shift_ev(evs, (0, 2, 4, 1 if strong == "special" else 3), 5, need)
        # Step 2: if max EVs with neutral nature still too slow, upgrade to +Spe nature.
        if current_spe(nature, evs) < req_min - 0.5:
            nature = "jolly" if strong == "physical" else "timid"
            if evs[5] < 252:
                shift_ev(evs, (0, 2, 4, 1, 3), 5, 252 - evs[5])

    if req_max is not None and current_spe(nature, evs) > req_max + 0.5:
        # Step 1: drop +Spe nature to neutral if needed.
        if NATURES[nature][0] == "spe":
            nature = "adamant" if strong == "physical" else "modest"
        # Step 2: drain Speed EVs into HP until <= req_max.
        if current_spe(nature, evs) > req_max + 0.5 and evs[5] > 0:
            freed = evs[5]
            evs[5] = 0
            add_hp = min(252 - evs[0], freed)
            evs[0] += add_hp
            rem = freed - add_hp
            if rem > 0:
                evs[4] = min(252, evs[4] + rem)
        # Step 3: if 0 Spe EV neutral nature is still too fast, use -Spe nature.
        if current_spe(nature, evs) > req_max + 0.5:
            if attacker:
                nature = "brave" if strong == "physical" else "quiet"
            else:
                nature = "relaxed" if NATURES[nature][0] == "def" else "sassy"

    return nature, tuple(evs)


def _normalize_wall_hp(evs):
    """Normalize 248-HP odd-SR defensive spreads to 252 HP (moving 4 EVs from largest non-HP/Spe defense)."""
    if evs[0] != 248:
        return evs
    vec = list(evs)
    for idx in (4, 2, 1, 3) if vec[4] >= vec[2] else (2, 4, 1, 3):
        if vec[idx] >= 4:
            vec[idx] -= 4
            vec[0] = 252
            return tuple(vec)
    return evs


def _sample_chaos_spread(species, item, moves, rng, physical, special, bulky_setup, attacker, strong, is_slow_tr, clues):
    """Sample a role-compatible empirical 2026 Smogon Chaos spread if available, else return None."""
    if any(move in SLOW_TR_MOVES for move in moves) and item != "choicescarf":
        return None
    table = _load_chaos_spreads()
    if not table:
        return None
    sp_key = species if species in table else _normalize_form(species)
    raw = table.get(sp_key)
    if not raw:
        return None

    base = DATA.pokedex[species]["baseStats"]
    move_set = set(moves)
    is_mixed = physical >= 2 and special >= 2
    atk_idx = 1 if strong == "physical" else 3
    opp_idx = 3 if strong == "physical" else 1
    atk_stat = "atk" if strong == "physical" else "spa"
    uses_bodypress = "bodypress" in move_set

    filtered = []
    for weight, nat, evs in raw:
        up, down = NATURES[nat]
        if item == "choicescarf":
            if evs[5] < 120 or down == "spe":
                continue
            if not is_mixed and nat in MIXED_DEF_DROP_NATURES:
                continue
            if not uses_bodypress and evs[atk_idx] < 100 and (physical + special) >= 2:
                continue
        elif item in CHOICE_ITEMS:
            if down == atk_stat:
                continue
            if not is_mixed and nat in MIXED_DEF_DROP_NATURES:
                continue
            if evs[atk_idx] < 120:
                continue
            if base["spe"] >= 90 and evs[5] < 180:
                continue
        elif item in OFFENSIVE:
            if down == atk_stat and not uses_bodypress:
                continue
            if not is_mixed and evs[opp_idx] >= 200 and evs[atk_idx] < 100:
                continue
        elif bulky_setup:
            if evs[0] < 80 and evs[2] < 80 and evs[4] < 80:
                continue
            if not is_mixed and evs[opp_idx] >= 200:
                continue
        elif not attacker:
            if evs[0] < 160 and evs[2] < 160 and evs[4] < 160:
                continue
            if not is_mixed and evs[opp_idx] >= 200:
                continue
            evs = _normalize_wall_hp(evs)
        else:
            if down == atk_stat and not uses_bodypress:
                continue
            if not is_mixed and evs[opp_idx] >= 200 and evs[atk_idx] < 100:
                continue
        filtered.append((weight, nat, evs))

    if not filtered:
        return None

    # Drop tiny noise tail (< 4% within the matched role bucket) so main role spreads stay clean.
    tot_w = sum(w for w, _, _ in filtered) or 1.0
    pruned = [(w, nat, evs) for w, nat, evs in filtered if w / tot_w >= 0.04] or filtered[:1]

    # If turn-order speed clues exist, prefer Chaos spreads that already satisfy the observed speed bounds.
    if clues is not None and (clues.min_speed is not None or clues.max_speed is not None):
        mult = 1.5 if item == "choicescarf" else 1.0
        speed_ok = []
        for w, nat, evs in pruned:
            spe = stats(species, nat, evs)["spe"] * mult
            if clues.min_speed is not None and spe < clues.min_speed - 1.5:
                continue
            if clues.max_speed is not None and spe > clues.max_speed + 1.5:
                continue
            speed_ok.append((w, nat, evs))
        if speed_ok:
            pruned = speed_ok

    chosen = rng.choices(pruned, weights=[w for w, _, _ in pruned])[0]
    return chosen[1], chosen[2]


def spread(species, item, moves, rng, clues=None):
    """Estimated (nature, EVs). EV order is HP, Atk, Def, SpA, SpD, Spe."""
    base = DATA.pokedex[species]["baseStats"]
    entries = [DATA.moves.get(move, {}) for move in moves]
    physical = sum(entry.get("category") == "Physical" for entry in entries)
    special = sum(entry.get("category") == "Special" for entry in entries)
    support = max(0, len(moves) - physical - special)
    bulky_setup = any(move in BULKY_SETUP for move in moves) and item not in OFFENSIVE
    attacker = item in OFFENSIVE or any(move in SETUP for move in moves) or (support <= 1 and not bulky_setup)
    strong = "special" if (special, base["spa"]) > (physical, base["atk"]) else "physical"
    is_slow_tr = (
        item != "choicescarf"
        and base["spe"] <= 55
        and (any(move in SLOW_TR_MOVES for move in moves) or species in SLOW_TR_SPECIES)
    )
    attack = (252, 0) if strong == "physical" else (0, 252)

    empirical = _sample_chaos_spread(
        species, item, moves, rng, physical, special, bulky_setup, attacker, strong, is_slow_tr, clues
    )
    if empirical is not None:
        nature, evs = empirical
    elif is_slow_tr:
        if not attacker:
            if rng.random() < 0.5:
                nature, evs = "relaxed", (252, 0, 252, 0, 4, 0)
            else:
                nature, evs = "sassy", (252, 0, 4, 0, 252, 0)
        else:
            nature, evs = ("brave" if strong == "physical" else "quiet"), (252, attack[0], 0, attack[1], 4, 0)
    elif bulky_setup and base["spe"] < 85:
        if rng.random() < 0.6:
            nature, evs = ("impish" if strong == "physical" else "bold"), (252, 0, 252, 0, 4, 0)
        else:
            nature, evs = ("careful" if strong == "physical" else "calm"), (252, 0, 4, 0, 252, 0)
    elif not attacker:
        if rng.random() < 0.5:
            nature, evs = ("impish" if strong == "physical" else "bold"), (252, 0, 252, 0, 4, 0)
        else:
            nature, evs = ("careful" if strong == "physical" else "calm"), (252, 0, 4, 0, 252, 0)
    elif base["spe"] >= 80 or item == "choicescarf":
        nature, evs = ("jolly" if strong == "physical" else "timid"), (0, attack[0], 0, attack[1], 4, 252)
    elif base["spe"] >= 60 and item not in {"assaultvest", "leftovers"} and (base["hp"] + base["def"] + base["spd"]) < 280:
        nature, evs = ("adamant" if strong == "physical" else "modest"), (0, attack[0], 0, attack[1], 4, 252)
    else:
        nature, evs = ("adamant" if strong == "physical" else "modest"), (252, attack[0], 0, attack[1], 4, 0)

    if clues is not None and (clues.min_speed is not None or clues.max_speed is not None):
        nature, evs = _adjust_spread_for_speed(species, nature, evs, strong, attacker, item, clues)
    return nature, evs


NATURES = {
    "impish": ("def", "spa"), "bold": ("def", "atk"), "careful": ("spd", "spa"), "calm": ("spd", "atk"),
    "jolly": ("spe", "spa"), "timid": ("spe", "atk"), "adamant": ("atk", "spa"), "modest": ("spa", "atk"),
    "brave": ("atk", "spe"), "quiet": ("spa", "spe"), "relaxed": ("def", "spe"), "sassy": ("spd", "spe"),
    "naive": ("spe", "spd"), "hasty": ("spe", "def"), "lonely": ("atk", "def"), "mild": ("spa", "def"),
    "rash": ("spa", "spd"), "naughty": ("atk", "spd"), "lax": ("def", "spd"), "gentle": ("spd", "def"),
    "serious": (None, None), "hardy": (None, None), "docile": (None, None), "bashful": (None, None),
    "quirky": (None, None),
}


def stats(species, nature, evs, level=100, ivs=None):
    base = DATA.pokedex[species]["baseStats"]
    up, down = NATURES[nature]
    if ivs is None:
        iv_map = None
    elif isinstance(ivs, dict):
        iv_map = ivs
    else:
        iv_map = dict(zip(("hp", "atk", "def", "spa", "spd", "spe"), ivs))
    result = {}
    for name, ev in zip(("hp", "atk", "def", "spa", "spd", "spe"), evs):
        iv = iv_map.get(name, 31) if iv_map is not None else 31
        core = (2 * base[name] + iv + ev // 4) * level // 100
        value = core + level + 10 if name == "hp" else core + 5
        result[name] = value * 11 // 10 if name == up else value * 9 // 10 if name == down else value
    return result


def _draw_set(entries, weights, rng, quantile):
    if quantile is None:
        return rng.choices(entries, weights=weights)[0]
    if not 0 <= quantile < 1:
        raise ValueError("Set quantile outside [0, 1)")
    # Keep each Tera type contiguous without breaking item/move correlations.
    ordered = sorted(zip(entries, weights), key=lambda pair: (pair[0][4], sorted(pair[0][5:])))
    threshold = quantile * sum(weights)
    cumulative = 0.
    for entry, weight in ordered:
        cumulative += weight
        if threshold < cumulative:
            return entry
    return ordered[-1][0]


class SetGuesser:
    def __init__(self, path=None):
        resolved = Path(path) if path is not None else PATH
        payload = _load_json_auto(resolved)
        self.sets = payload["sets"]
        self.chaos = payload.get("chaos", {})
        self.metadata = {k: v for k, v in payload.items() if k not in ("sets", "chaos")}
        self.source_path = resolved

    def _lookup_names(self, names):
        """Expand form names with battle-form normalization and baseSpecies fallback."""
        expanded = []
        for raw in names:
            if not raw:
                continue
            cleaned = _clean_id(raw)
            norm = _normalize_form(cleaned)
            for cand in (raw, cleaned, norm):
                if cand and cand not in expanded:
                    expanded.append(cand)
        for cand in list(expanded):
            entry = DATA.pokedex.get(cand)
            if entry and entry.get("baseSpecies"):
                base = _clean_id(entry["baseSpecies"])
                if base and base not in expanded:
                    expanded.append(base)
        return expanded

    def chaos_profile(self, names):
        """Return 2026 Smogon Chaos marginal profile for a species if loaded, else None."""
        chaos = getattr(self, "chaos", None)
        if not chaos:
            return None
        for name in self._lookup_names(names):
            if name in chaos:
                return chaos[name]
        return None

    def _speed_consistent(self, species, entry_item, clues):
        if clues is None or (clues.min_speed is None and clues.max_speed is None):
            return True
        min_raw, _, max_raw = speed_bounds(species)
        mult = 1.5 if entry_item == "choicescarf" else 1.0
        if clues.min_speed is not None and max_raw * mult < clues.min_speed - 1.5:
            return False
        if clues.max_speed is not None and min_raw * mult > clues.max_speed + 1.5:
            return False
        return True

    def _speed_weight(self, species, entry_item, clues):
        if clues is None or (clues.min_speed is None and clues.max_speed is None):
            return 1.0
        _, neutral_0ev, _ = speed_bounds(species)
        if entry_item == "choicescarf" and clues.max_speed is not None and neutral_0ev * 1.5 > clues.max_speed + 1.5:
            return 0.1
        return 1.0

    @staticmethod
    def _choice_exclusions(item, clues):
        # Preserve the tracker’s move-lock evidence even when soft set filters
        # need to be relaxed. A known current item always takes precedence.
        if item is None and clues is not None and CHOICE_ITEMS <= clues.excluded_items:
            return CHOICE_ITEMS
        return ()

    def candidates(self, names, moves=(), item=None, ability=None, tera=None, not_items=(), clues=None):
        """Sets agreeing with everything revealed, dropping the least reliable clues first if none do.

        `item=None` means unknown or already lost, so it rules nothing out.
        """
        pool = self.pool(names)
        forbidden = self._choice_exclusions(item, clues)
        if forbidden:
            pool = [entry for entry in pool if entry[2] not in forbidden]
        excluded_items = set(not_items)
        excluded_abilities = set()
        if clues is not None:
            excluded_items.update(clues.effective_excluded_items(unknown_item=(item is None)))
            excluded_abilities.update(clues.excluded_abilities)
        species_key = next((n for n in self._lookup_names(names) if n in DATA.pokedex), names[0] if names else "")
        ladder = ((1, 1, 1, 1), (1, 1, 0, 1), (1, 1, 0, 0), (1, 0, 0, 1), (1, 0, 0, 0), (0, 0, 0, 0))
        for use_item, use_ability, use_tera, use_speed in ladder:
            found = [
                entry for entry in pool
                if set(moves) <= set(entry[5:])
                and not (use_item and (item and entry[2] != item or entry[2] in excluded_items))
                and not (use_ability and ((ability and entry[3] != ability) or entry[3] in excluded_abilities))
                and not (use_tera and tera and entry[4] != tera)
                and (not use_speed or self._speed_consistent(species_key, entry[2], clues))
            ]
            if found:
                return found
        return []

    def pool(self, names):
        """All sets for a species, narrowed to the exact form when that form has its own."""
        lookup = self._lookup_names(names)
        pool = next((self.sets[name] for name in lookup if name in self.sets), [])
        if not pool:
            return []
        target = _normalize_form(names[0]) if names else ""
        return [entry for entry in pool if entry[1] == target] or pool

    def _partial_move_candidates(self, pool, species_key, moves, item, ability, tera, excluded_items, excluded_abilities, clues):
        """Find entries in `pool` with maximum overlap with `moves`, honoring clues when possible."""
        move_set = set(moves)
        if not pool or not move_set:
            return []
        scored = [(len(move_set & set(entry[5:])), entry) for entry in pool]
        best_overlap = max((ov for ov, _ in scored), default=0)
        if best_overlap <= 0:
            return []
        top_entries = [entry for ov, entry in scored if ov == best_overlap]
        ladder = ((1, 1, 1, 1), (1, 1, 0, 1), (1, 0, 0, 1), (1, 0, 0, 0), (0, 0, 0, 0))
        for use_item, use_ability, use_tera, use_speed in ladder:
            found = [
                entry for entry in top_entries
                if not (use_item and (item and entry[2] != item or entry[2] in excluded_items))
                and not (use_ability and ((ability and entry[3] != ability) or entry[3] in excluded_abilities))
                and not (use_tera and tera and entry[4] != tera)
                and (not use_speed or self._speed_consistent(species_key, entry[2], clues))
            ]
            if found:
                return found
        return top_entries

    def sample(self, names, rng, moves=(), item=None, ability=None, tera=None, not_items=(), clues=None, *, quantile=None):
        """One plausible full set as a dict. Revealed facts always override the guess."""
        moves = list(dict.fromkeys(moves))[:4]
        species_key = next((n for n in self._lookup_names(names) if n in DATA.pokedex), names[0] if names else "")
        found = self.candidates(names, moves, item, ability, tera, not_items, clues=clues)
        if found:
            weights = [max(1e-6, entry[0] * self._speed_weight(species_key, entry[2], clues)) for entry in found]
            entry = _draw_set(found, weights, rng, quantile)
            guess = {"item": entry[2], "ability": entry[3], "tera": entry[4], "moves": list(entry[5:])}
        else:
            # Unseen move/clue combination: first match maximal partial move overlap, else use Chaos / pool marginals.
            pool = self.pool(names)
            forbidden = self._choice_exclusions(item, clues)
            if forbidden:
                pool = [entry for entry in pool if entry[2] not in forbidden]
            excluded_items = set(not_items)
            excluded_abilities = set()
            if clues is not None:
                excluded_items.update(clues.effective_excluded_items(unknown_item=(item is None)))
                excluded_abilities.update(clues.excluded_abilities)
            has_status = any(DATA.moves.get(m, {}).get("category") == "Status" for m in moves)
            if has_status and item is None:
                excluded_items.add("assaultvest")

            partial = self._partial_move_candidates(
                pool, species_key, moves, item, ability, tera, excluded_items, excluded_abilities, clues
            )
            if partial:
                weights = [max(1e-6, entry[0] * self._speed_weight(species_key, entry[2], clues)) for entry in partial]
                entry = _draw_set(partial, weights, rng, quantile)
                chaos = self.chaos_profile(names)
                if chaos and chaos.get("moves"):
                    move_rank = chaos["moves"]
                else:
                    move_rank = Counter()
                    for p_entry in pool:
                        move_rank.update({m: p_entry[0] for m in p_entry[5:]})
                extras = sorted(
                    (m for m in entry[5:] if m not in moves),
                    key=lambda m: -move_rank.get(m, 0.0),
                )
                filled_moves = moves + extras[: 4 - len(moves)]
                if len(filled_moves) < 4:
                    more = sorted(
                        (m for m in move_rank if m not in filled_moves),
                        key=lambda m: -move_rank.get(m, 0.0),
                    )
                    filled_moves += more[: 4 - len(filled_moves)]
                guess = {"item": entry[2], "ability": entry[3], "tera": entry[4], "moves": filled_moves}
            else:
                chaos = self.chaos_profile(names)
                if chaos:
                    item_opts = [
                        (k, v * self._speed_weight(species_key, k, clues))
                        for k, v in chaos.get("items", {}).items()
                        if k not in excluded_items and self._speed_consistent(species_key, k, clues)
                    ]
                    if not item_opts:
                        item_opts = [(k, v) for k, v in chaos.get("items", {}).items() if k not in forbidden]
                    fallback_item = (
                        rng.choices([k for k, _ in item_opts], weights=[max(1e-6, w) for _, w in item_opts])[0]
                        if item_opts else "leftovers"
                    )
                    ab_opts = [
                        (k, v) for k, v in chaos.get("abilities", {}).items() if k not in excluded_abilities
                    ] or list(chaos.get("abilities", {}).items())
                    fallback_ab = (
                        rng.choices([k for k, _ in ab_opts], weights=[max(1e-6, w) for _, w in ab_opts])[0]
                        if ab_opts else None
                    )
                    tera_opts = list(chaos.get("teras", {}).items())
                    fallback_tera = (
                        rng.choices([k for k, _ in tera_opts], weights=[max(1e-6, w) for _, w in tera_opts])[0]
                        if tera_opts else None
                    )
                    eff_item = item or fallback_item
                    move_pool = [
                        m for m, _ in sorted(chaos.get("moves", {}).items(), key=lambda kv: -kv[1])
                        if m not in moves and not (eff_item == "assaultvest" and DATA.moves.get(m, {}).get("category") == "Status")
                    ]
                    guess = {
                        "item": fallback_item,
                        "ability": fallback_ab,
                        "tera": fallback_tera,
                        "moves": moves + move_pool[: 4 - len(moves)],
                    }
                else:
                    common = Counter()
                    for entry in pool:
                        common.update({move: entry[0] for move in entry[5:]})
                    fill = [move for move, _ in common.most_common() if move not in moves]
                    fallback_item = next(
                        (entry[2] for entry in pool if entry[2] not in excluded_items and self._speed_consistent(species_key, entry[2], clues)),
                        pool[0][2] if pool else "leftovers",
                    )
                    guess = {
                        "item": fallback_item,
                        "ability": pool[0][3] if pool else None,
                        "tera": pool[0][4] if pool else None,
                        "moves": moves + fill[: 4 - len(moves)],
                    }
        guess.update({key: value for key, value in (("item", item), ("ability", ability), ("tera", tera)) if value})
        return guess
