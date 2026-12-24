"""Turn one player's view of the battle into arrays: field, twelve Pokémon, four moves and the last four turns.

`V3_MANIFEST` names every number, so a feature can be found by name.
"""

import math
from collections import deque

import numpy as np

from showdown_transformer.features import candidate_mask, identifier, sorted_options
from showdown_transformer.mechanics import CHART, IMMUNE, chance_faster, damage, effectiveness, real_types, species_data, speed_range
from showdown_transformer.native_backend import native
from showdown_transformer.observation_base import BOOSTS, HAZARDS, MOVES, OWN, STATS, pp_left
from showdown_transformer.raw_sidecar import (
    TERRAIN_IDS,
    TERRAIN_NAMES,
    V3_VOLATILES,
    VOLATILE_BIT,
    WEATHER_IDS,
    WEATHER_NAMES,
    normalize_volatile,
)
from showdown_transformer.vocabulary import NAMES, index

_NATIVE_ROWS = native.V3Rows(NAMES, CHART, IMMUNE) if native is not None else None

VERSION_V3 = 3
EVENTS_V3 = 4
EVENT_START_V3 = 17
TOKENS_V3 = 21  # 1 field + 6 own + 6 opp + 4 moves + 4 recent-turn event tokens

SHAPES_V3 = {
    "field_cat": ((6,), np.int16),
    "field_num": ((46,), np.float16),
    "mon_cat": ((12, 8), np.int16),
    "mon_moves": ((12, 4), np.int16),
    "mon_num": ((12, 60), np.float16),
    "move_cat": ((4, 3), np.int16),
    "move_num": ((4, 9), np.float16),
    "event_cat": ((EVENTS_V3, 6), np.int16),
    "event_num": ((EVENTS_V3, 6), np.float16),
    "present": ((TOKENS_V3,), np.bool_),
    "mask": ((13,), np.bool_),
}

# Explicit named feature manifests for lossless V2 -> V3 column transfer.
V2_MANIFEST = {
    "field_cat": [
        "weather", "battle_field", "player_conditions", "opponent_conditions",
        "player_prev_move", "opponent_prev_move",
    ],
    "field_num": [
        "opponents_remaining", "alive", "forced_switch", "can_tera",
        "own_sr", "own_spikes_any", "own_tspikes_any", "own_web",
        "opp_sr", "opp_spikes_any", "opp_tspikes_any", "opp_web",
    ],
    "mon_cat": ["species", "item", "ability", "type0", "type1", "tera_type", "status", "effect"],
    "mon_num": [
        "health", "level", "seen", "fainted",
        *(f"base_{s}" for s in STATS),
        *(f"boost_{b}" for b in BOOSTS),
        "pp0", "pp1", "pp2", "pp3", "known_moves_frac",
        "speed_lo", "speed_hi", "chance_faster",
        "danger", "taken", "taken_frac", "dealt",
    ],
    "move_cat": ["move_name", "move_type", "category"],
    "move_num": [
        "base_power", "accuracy", "priority", "current_pp", "pp_left",
        "effectiveness", "stab", "hit", "hit_frac",
    ],
}

V3_MANIFEST = {
    "field_cat": [
        "weather",
        "battle_field",          # Exact terrain (Trick Room moved to dedicated duration slots)
        "player_conditions",     # Kept for lossless V2 compatibility (latest own condition)
        "opponent_conditions",   # Kept for lossless V2 compatibility (latest opp condition)
        "opponent_tera_species", # NEW (R3): which opponent species used Tera (replaces dropped player_prev_move!)
        "opponent_prev_move",    # Kept from V2
    ],
    "field_num": [
        # First 12 match V2 identically (exact copy at transfer)
        *V2_MANIFEST["field_num"],
        # R1 exact own side layers & turns (7)
        "own_spikes_layers", "own_tspikes_layers",
        "own_reflect_turns", "own_light_screen_turns", "own_aurora_veil_turns",
        "own_tailwind_turns", "own_safeguard_turns",
        # R1 exact opp side layers & turns (7)
        "opp_spikes_layers", "opp_tspikes_layers",
        "opp_reflect_turns", "opp_light_screen_turns", "opp_aurora_veil_turns",
        "opp_tailwind_turns", "opp_safeguard_turns",
        # R1 exact field durations (4)
        "weather_turns", "terrain_turns", "trick_room_active", "trick_room_turns",
        # R2 time / turn counter (2)
        "turn_linear", "turn_log",
        # R3 opponent Tera state (2)
        "opponent_can_tera", "opponent_has_terastallized",
        # R5(a) rating conditioning (3)
        "rating_norm", "is_rated", "is_tournament",
        # Sidecar exactness indicator (1)
        "has_exact_sidecar",
        # High-Elo pending timers & active counters (8): Wish, Future Sight, Protect streak, Toxic/Sleep counter
        "own_wish_turns", "own_future_sight_turns", "own_protect_count", "own_status_counter",
        "opp_wish_turns", "opp_future_sight_turns", "opp_protect_count", "opp_status_counter",
    ],
    "mon_cat": list(V2_MANIFEST["mon_cat"]),
    "mon_num": [
        *V2_MANIFEST["mon_num"],
        *(f"vol_{name}" for name in V3_VOLATILES),  # 24 multi-hot exact volatiles (R1)
        "is_terastallized",                         # 1 explicit flag (R3)
        *(f"delta_exact_{s}" for s in STATS),       # 6 zero-shift residual own-stat deltas (R6)
    ],
    "move_cat": list(V2_MANIFEST["move_cat"]),
    "move_num": list(V2_MANIFEST["move_num"]),
}

assert len(V3_MANIFEST["field_cat"]) == SHAPES_V3["field_cat"][0][0]
assert len(V3_MANIFEST["field_num"]) == SHAPES_V3["field_num"][0][0]
assert len(V3_MANIFEST["mon_cat"]) == SHAPES_V3["mon_cat"][0][1]
assert len(V3_MANIFEST["mon_num"]) == SHAPES_V3["mon_num"][0][1]
assert len(V3_MANIFEST["move_cat"]) == SHAPES_V3["move_cat"][0][1]
assert len(V3_MANIFEST["move_num"]) == SHAPES_V3["move_num"][0][1]

DEFAULT_LIVE_RATING = 1950
DEFAULT_LIVE_TOURNAMENT = True

_LIVE_TIMED = {
    "REFLECT": (4, 5),
    "LIGHT_SCREEN": (5, 5),
    "AURORA_VEIL": (6, 5),
    "TAILWIND": (7, 4),
    "SAFEGUARD": (8, 5),
}


def _live_side_tuple(view, conditions, active_mon=None):
    side = [0] * 13
    for kind, val in conditions.items():
        name = kind.name
        if name == "STEALTH_ROCK":
            side[0] = 1
        elif name == "SPIKES":
            side[1] = min(3, max(1, int(val)))
        elif name == "TOXIC_SPIKES":
            side[2] = min(2, max(1, int(val)))
        elif name == "STICKY_WEB":
            side[3] = 1
        elif name in _LIVE_TIMED:
            slot, length = _LIVE_TIMED[name]
            side[slot] = max(1, min(8, length - (view.turn - int(val))))
    if active_mon is not None:
        side[11] = min(3, max(0, int(getattr(active_mon, "protect_counter", 0) or 0)))
        st = getattr(active_mon, "status", None)
        if st is not None and st.name in ("TOX", "SLP"):
            side[12] = min(8, max(1, int(getattr(active_mon, "status_counter", 0) or 1)))
    return tuple(side)


def _live_vol_mask(pokemon):
    if pokemon is None:
        return 0
    mask = 0
    for eff in pokemon.effects:
        vol = normalize_volatile(eff.name)
        if vol is not None:
            mask |= 1 << VOLATILE_BIT[vol]
    return mask


def extract_v3_live_extras(view, request=None):
    """Build exact R1/R2/R3/R5/R6 extras directly from a live `poke-env` `Battle` view."""
    own_side = _live_side_tuple(view, view.side_conditions, active_mon=view.active_pokemon)
    opp_side = _live_side_tuple(view, view.opponent_side_conditions, active_mon=view.opponent_active_pokemon)

    w_id = w_turns = t_id = t_turns = tr_turns = grav_turns = 0
    for w, started in view.weather.items():
        wid = WEATHER_IDS.get(identifier(w.name), 0)
        if wid > 0:
            w_id = wid
            w_turns = max(1, min(8, 5 - (view.turn - int(started))))
            break
    for f, started in view.fields.items():
        fname = identifier(f.name)
        if fname in TERRAIN_IDS and TERRAIN_IDS[fname] > 0:
            t_id = TERRAIN_IDS[fname]
            t_turns = max(1, min(8, 5 - (view.turn - int(started))))
        elif fname == "trickroom":
            tr_turns = max(1, min(5, 5 - (view.turn - int(started))))
        elif fname == "gravity":
            grav_turns = max(1, min(5, 5 - (view.turn - int(started))))

    own_vol = _live_vol_mask(view.active_pokemon)
    opp_vol = _live_vol_mask(view.opponent_active_pokemon)

    # Exact own stats from Showdown request (R6)
    exact_stats = {}
    req = request if request is not None else getattr(view, "last_request", None)
    if req and "side" in req and "pokemon" in req["side"]:
        for entry in req["side"]["pokemon"]:
            st = entry.get("stats")
            if not st:
                continue
            ident = entry.get("ident", "")
            mon = view.team.get(ident)
            species = mon.species if mon is not None else identifier(entry.get("details", "").split(",")[0])
            cond = str(entry.get("condition", "")).split()[0]
            max_hp = int(cond.split("/")[1]) if "/" in cond else None
            row = {k: int(v) for k, v in st.items() if k in ("atk", "def", "spa", "spd", "spe")}
            if max_hp is not None:
                row["hp"] = max_hp
            elif mon is not None and mon.max_hp:
                row["hp"] = int(mon.max_hp)
            if species:
                exact_stats[species] = row

    opp_tera_species = None
    for p in view.opponent_team.values():
        if getattr(p, "is_terastallized", False):
            opp_tera_species = p.species
            break

    roster = {p.base_species for p in view.teampreview_opponent_team}
    opp_bench_public = {}
    for p in view.opponent_team.values():
        if p.active or p.fainted:
            continue
        key = p.species if p.species in roster else (p.base_species if p.base_species in roster else p.species)
        st = identifier(p.status.name) if p.status is not None else "nostatus"
        opp_bench_public[key] = (float(p.current_hp_fraction), st)

    return {
        "v3_condition_order": (
            tuple(identifier(k.name) for k in view.side_conditions),
            tuple(identifier(k.name) for k in view.opponent_side_conditions),
        ),
        "v3_own_side": own_side,
        "v3_opp_side": opp_side,
        "v3_field": (w_id, w_turns, t_id, t_turns, tr_turns, grav_turns),
        "v3_own_vol": own_vol,
        "v3_opp_vol": opp_vol,
        "v3_turn": max(1, int(getattr(view, "turn", 1))),
        "v3_rating": DEFAULT_LIVE_RATING,
        "v3_is_tournament": DEFAULT_LIVE_TOURNAMENT,
        "v3_has_exact_sidecar": True,
        "v3_own_exact_stats": exact_stats,
        "v3_opp_tera_species": opp_tera_species,
        "v3_opp_bench_public": opp_bench_public,
    }


def _baseline_stat(mon, stat_name):
    base = float(mon.get("base_" + stat_name, 0))
    if base <= 0:
        return 0.0
    return 2.0 * base + (162.0 if stat_name == "hp" else 57.0)


def _rating_features(rating, is_tournament):
    is_tourn = 1.0 if is_tournament else 0.0
    if rating and int(rating) > 0:
        clipped = min(max(float(rating), 1400.0), 2100.0)
        return (clipped - 1400.0) / 700.0, 1.0, is_tourn
    # Unrated tournament (Smogtours) defaults to high-level rating signal.
    return (0.85 if is_tournament else 0.5), 0.0, is_tourn


class EncoderV3:
    """Stateful V3 battle encoder with exact R1/R2/R3/R5/R6 features and zero-mutation search helpers."""

    version = VERSION_V3

    def __init__(self):
        self.opponents = {}          # preview name -> last known public record
        self.hazards = {"player": set(), "opponent": set()}
        self.previous = None         # (opp active preview name, opponents remaining)
        self.condition_order = None
        self.turn = 0
        self.events = deque(maxlen=EVENTS_V3)  # newest first (appendleft)
        self._last_own_active = None
        self._last_opp_active = None
        self._last_can_tera = True
        self.opp_tera_species = None
        self._seen_opp_tera = set()
        # Live Wish / Future Sight fallback timers (ticks down on each turn advance when not supplied by sidecar/poke-engine)
        self._wish = [0, 0]
        self._future_sight = [0, 0]

    def _key(self, state):
        mon, roster = state["opponent_active_pokemon"], state["opponent_teampreview"]
        for name in (mon.get("name"), mon.get("base_species")):
            if name in roster:
                return name
        return mon.get("name")

    def observe(self, state):
        """Update opponent memory, opponent Tera state, turn counter, and recent-turn event ring buffer."""
        mon = state.get("opponent_active_pokemon")
        own = state.get("player_active_pokemon") or {}
        remaining = state["opponents_remaining"]
        key = self._key(state) if mon else None

        self.condition_order = state.get("v3_condition_order")

        # Detect turn advance & record recent-turn event (R2)
        forced = bool(state.get("forced_switch", False))
        explicit_turn = state.get("v3_turn")
        if explicit_turn is not None:
            turn_advanced = int(explicit_turn) > self.turn
            self.turn = max(self.turn, int(explicit_turn))
        else:
            turn_advanced = (not forced) and (self.turn == 0 or self._last_own_active is not None)
            if not forced:
                self.turn += 1

        own_name = own.get("name") or "nospecies"
        opp_name = (mon.get("name") if mon else None) or "nospecies"

        # Detect opponent Tera usage (R3)
        explicit_opp_tera = state.get("v3_opp_tera_species")
        opp_used_tera_now = False
        opp_tera_type_now = "notype"
        if explicit_opp_tera and not self.opp_tera_species:
            self.opp_tera_species = explicit_opp_tera
            opp_used_tera_now = True
            opp_tera_type_now = (mon.get("tera_type") if mon else "notype") or "notype"
        if mon:
            tt = mon.get("tera_type", "notype")
            if tt and tt != "notype" and key not in self._seen_opp_tera:
                self._seen_opp_tera.add(key)
                if not self.opp_tera_species:
                    self.opp_tera_species = key or opp_name
                    opp_used_tera_now = True
                    opp_tera_type_now = tt

        can_tera_now = bool(state.get("can_tera", False))
        our_used_tera_now = bool(self._last_can_tera and not can_tera_now)
        our_tera_type_now = (own.get("tera_type", "notype") if our_used_tera_now else "notype") or "notype"

        if turn_advanced and self._last_own_active is not None and self.turn > 1:
            our_switched = own_name != self._last_own_active
            opp_switched = opp_name != self._last_opp_active
            our_act_kind = "species" if our_switched else "move"
            our_act_val = own_name if our_switched else state.get("player_prev_move", {}).get("name", "nomove")
            opp_act_kind = "species" if opp_switched else "move"
            opp_act_val = opp_name if opp_switched else state.get("opponent_prev_move", {}).get("name", "nomove")
            # Tick Wish & Future Sight trackers for live poke-env parity with raw_sidecar / poke-engine
            for i in (0, 1):
                if self._wish[i] > 0:
                    self._wish[i] -= 1
                if self._future_sight[i] > 0:
                    self._future_sight[i] -= 1
            if not our_switched:
                if our_act_val == "wish":
                    self._wish[0] = 1
                elif our_act_val in ("futuresight", "doomdesire"):
                    self._future_sight[1] = 2
            if not opp_switched:
                if opp_act_val == "wish":
                    self._wish[1] = 1
                elif opp_act_val in ("futuresight", "doomdesire"):
                    self._future_sight[0] = 2
            self.events.appendleft({
                "our_species": self._last_own_active,
                "our_act_kind": our_act_kind,
                "our_act_val": our_act_val,
                "opp_species": self._last_opp_active or "nospecies",
                "opp_act_kind": opp_act_kind,
                "opp_act_val": opp_act_val,
                "our_tera_type": our_tera_type_now,
                "opp_tera_type": opp_tera_type_now,
                "our_was_switch": float(our_switched),
                "opp_was_switch": float(opp_switched),
                "our_used_tera": float(our_used_tera_now),
                "opp_used_tera": float(opp_used_tera_now),
            })

        self._last_own_active = own_name
        self._last_opp_active = opp_name
        self._last_can_tera = can_tera_now

        # Standard V2 opponent roster + fainted tracking
        fainted = state.get("opponent_fainted")
        if fainted is not None:
            for name, record in self.opponents.items():
                if record["hp_pct"] == 0 and name not in fainted:
                    record.update(hp_pct=0.5, status="nostatus")
            for name, record in fainted.items():
                self.opponents[name] = {**record, "hp_pct": 0, "status": "fnt"}
        elif self.previous:
            old_key, old_remaining = self.previous
            losses = old_remaining - remaining - int(bool(mon) and mon["hp_pct"] == 0)
            if losses > 0 and old_key != key and old_key in self.opponents:
                self.opponents[old_key].update(hp_pct=0, status="fnt")
        if mon:
            self.opponents[key] = dict(mon)
        bench_updates = state.get("v3_opp_bench_public")
        if bench_updates:
            for name, (hp_pct, st) in bench_updates.items():
                if name != key and name in self.opponents and self.opponents[name].get("hp_pct", 0) > 0:
                    self.opponents[name]["hp_pct"] = hp_pct
                    self.opponents[name]["status"] = st
        self.previous = (key, remaining)

        for side, seen in self.hazards.items():
            shown = state[side + "_conditions"]
            if shown == "noconditions":
                seen.clear()
            elif shown in HAZARDS:
                seen.add(shown)

    def opponent_team(self, state):
        active = self._key(state) if state.get("opponent_active_pokemon") else None
        team = [(state.get("opponent_active_pokemon"), True)]
        for name in sorted(state["opponent_teampreview"]):
            if name == active:
                continue
            if name in self.opponents:
                record = {key: value for key, value in self.opponents[name].items() if not key.endswith("_boost")}
                record["effect"] = "noeffect"
                team.append((record, True))
            else:
                team.append(({
                    "name": name, "hp_pct": 1.0, "item": "unknownitem", "ability": "unknownability",
                    "status": "nostatus", "effect": "noeffect", "tera_type": "notype",
                    "lvl": 100, "moves": [], **species_data(name),
                }, False))
        return team[:6]

    def encode(self, state):
        self.observe(state)
        return self.arrays(state)

    def arrays(self, state, extra_event=None, disable_events=False):
        """Encode `state` into V3 numpy arrays. `extra_event` prepends 1 simulated turn for search leaves."""
        out = {key: np.zeros(shape, dtype=kind) for key, (shape, kind) in SHAPES_V3.items()}
        moves, switches = sorted_options(state)
        own = state.get("player_active_pokemon") or {}
        opponents = self.opponent_team(state)
        foe = opponents[0][0] or {}

        has_exact = bool(state.get("v3_has_exact_sidecar", False))
        own_side = state.get("v3_own_side")
        opp_side = state.get("v3_opp_side")
        v3_field = state.get("v3_field")

        if own_side is None:
            own_side = (
                1 if "stealthrock" in self.hazards["player"] else 0,
                1 if "spikes" in self.hazards["player"] else 0,
                1 if "toxicspikes" in self.hazards["player"] else 0,
                1 if "stickyweb" in self.hazards["player"] else 0,
                3 if state.get("player_conditions") == "reflect" else 0,
                3 if state.get("player_conditions") == "lightscreen" else 0,
                3 if state.get("player_conditions") == "auroraveil" else 0,
                2 if state.get("player_conditions") == "tailwind" else 0,
                3 if state.get("player_conditions") == "safeguard" else 0,
                self._wish[0], self._future_sight[0], 0, 0,
            )
        elif len(own_side) < 13:
            own_side = tuple(own_side) + (self._wish[0], self._future_sight[0], 0, 0)[:13 - len(own_side)]
        if opp_side is None:
            opp_side = (
                1 if "stealthrock" in self.hazards["opponent"] else 0,
                1 if "spikes" in self.hazards["opponent"] else 0,
                1 if "toxicspikes" in self.hazards["opponent"] else 0,
                1 if "stickyweb" in self.hazards["opponent"] else 0,
                3 if state.get("opponent_conditions") == "reflect" else 0,
                3 if state.get("opponent_conditions") == "lightscreen" else 0,
                3 if state.get("opponent_conditions") == "auroraveil" else 0,
                2 if state.get("opponent_conditions") == "tailwind" else 0,
                3 if state.get("opponent_conditions") == "safeguard" else 0,
                self._wish[1], self._future_sight[1], 0, 0,
            )
        elif len(opp_side) < 13:
            opp_side = tuple(opp_side) + (self._wish[1], self._future_sight[1], 0, 0)[:13 - len(opp_side)]

        own_wish = max(int(own_side[9]), self._wish[0]) if own_side[9] == 0 and self._wish[0] > 0 else int(own_side[9])
        own_fs = max(int(own_side[10]), self._future_sight[0]) if own_side[10] == 0 and self._future_sight[0] > 0 else int(own_side[10])
        opp_wish = max(int(opp_side[9]), self._wish[1]) if opp_side[9] == 0 and self._wish[1] > 0 else int(opp_side[9])
        opp_fs = max(int(opp_side[10]), self._future_sight[1]) if opp_side[10] == 0 and self._future_sight[1] > 0 else int(opp_side[10])
        if v3_field is None:
            w_id = WEATHER_IDS.get(identifier(state.get("weather", "noweather")), 0)
            bf = identifier(state.get("battle_field", "nofield"))
            t_id = TERRAIN_IDS.get(bf, 0)
            tr_turns = 3 if bf == "trickroom" else 0
            v3_field = (w_id, 3 if w_id > 0 else 0, t_id, 3 if t_id > 0 else 0, tr_turns, 0)

        w_id, w_turns, t_id, t_turns, tr_turns, _ = v3_field
        weather_str = WEATHER_NAMES[w_id] if has_exact and 0 <= w_id < len(WEATHER_NAMES) else state.get("weather", "noweather")
        terrain_str = TERRAIN_NAMES[t_id] if has_exact and 0 <= t_id < len(TERRAIN_NAMES) else state.get("battle_field", "nofield")

        opp_tera_sp = state.get("v3_opp_tera_species") or self.opp_tera_species
        opp_has_tera = 1.0 if opp_tera_sp else 0.0
        opp_can_tera = 1.0 - opp_has_tera

        turn_num = int(state.get("v3_turn", self.turn or 1))
        if extra_event is not None:
            turn_num += 1
        rating_norm, is_rated, is_tourn = _rating_features(
            state.get("v3_rating", DEFAULT_LIVE_RATING),
            state.get("v3_is_tournament", DEFAULT_LIVE_TOURNAMENT),
        )

        # Exact Tailwind from R1 side vector for accurate speed calculation!
        tail_own = own_side[7] > 0 or state.get("player_conditions") == "tailwind"
        tail_opp = opp_side[7] > 0 or state.get("opponent_conditions") == "tailwind"

        out["present"][0] = True
        out["field_cat"][:] = [
            index("weather", weather_str),
            index("field", terrain_str),
            index("side", state.get("player_conditions", "noconditions")),
            index("side", state.get("opponent_conditions", "noconditions")),
            index("species", opp_tera_sp) if opp_tera_sp else 0,
            index("move", state.get("opponent_prev_move", {}).get("name", "nomove")),
        ]
        alive = sum(mon.get("hp_pct", 0) > 0 for mon in [own, *switches])
        out["field_num"][:] = [
            # V2-compatible first 12 features
            state["opponents_remaining"] / 6.0,
            alive / 6.0,
            float(state["forced_switch"]),
            float(state["can_tera"]),
            float(own_side[0] > 0), float(own_side[1] > 0), float(own_side[2] > 0), float(own_side[3] > 0),
            float(opp_side[0] > 0), float(opp_side[1] > 0), float(opp_side[2] > 0), float(opp_side[3] > 0),
            # R1 exact own layers & turns (7)
            own_side[1] / 3.0, own_side[2] / 2.0,
            own_side[4] / 8.0, own_side[5] / 8.0, own_side[6] / 8.0, own_side[7] / 4.0, own_side[8] / 5.0,
            # R1 exact opp layers & turns (7)
            opp_side[1] / 3.0, opp_side[2] / 2.0,
            opp_side[4] / 8.0, opp_side[5] / 8.0, opp_side[6] / 8.0, opp_side[7] / 4.0, opp_side[8] / 5.0,
            # R1 exact field durations (4)
            w_turns / 8.0, t_turns / 8.0, float(tr_turns > 0), tr_turns / 5.0,
            # R2 time (2)
            min(turn_num / 60.0, 2.0), math.log1p(turn_num) / 4.0,
            # R3 opponent Tera (2)
            opp_can_tera, opp_has_tera,
            # R5(a) rating conditioning (3)
            rating_norm, is_rated, is_tourn,
            # Sidecar exact indicator (1)
            float(has_exact),
            # High-Elo pending timers & active counters (8)
            min(own_wish, 2) / 2.0, min(own_fs, 3) / 3.0, min(own_side[11], 3) / 3.0, min(own_side[12], 8) / 6.0,
            min(opp_wish, 2) / 2.0, min(opp_fs, 3) / 3.0, min(opp_side[11], 3) / 3.0, min(opp_side[12], 8) / 6.0,
        ]

        own_vol_mask = state.get("v3_own_vol")
        if own_vol_mask is None:
            v = normalize_volatile(own.get("effect", ""))
            own_vol_mask = (1 << VOLATILE_BIT[v]) if v is not None else 0
        opp_vol_mask = state.get("v3_opp_vol")
        if opp_vol_mask is None:
            v = normalize_volatile(foe.get("effect", ""))
            opp_vol_mask = (1 << VOLATILE_BIT[v]) if v is not None else 0

        exact_stats_map = state.get("v3_own_exact_stats") or {}
        # Prepare both rosters together. The native path crosses the extension
        # boundary once and computes the active/bench matchups in a single pass.
        rows = []
        for row, mon in enumerate([own, *switches]):
            if mon:
                ex = exact_stats_map.get(mon.get("name")) or exact_stats_map.get(mon.get("base_species"))
                rows.append((row, mon, True, own_vol_mask if row == 0 else 0,
                             bool(mon.get("is_terastallized", False)), ex))
        for row, (mon, seen) in enumerate(opponents, start=6):
            if mon:
                is_tera = bool(
                    mon.get("is_terastallized", False)
                    or (mon.get("tera_type", "notype") not in ("", "notype", None))
                    or (opp_tera_sp and mon.get("name") == opp_tera_sp)
                )
                rows.append((row, mon, seen, opp_vol_mask if row == 6 else 0, is_tera, None))

        if _NATIVE_ROWS is not None:
            packed = _NATIVE_ROWS.encode(rows, bool(tail_own), bool(tail_opp))
            values = np.frombuffer(packed, dtype=np.float64).reshape(12, 72)
            out["mon_num"][:] = values[:, :60]
            out["mon_cat"][:] = values[:, 60:68]
            out["mon_moves"][:] = values[:, 68:]
            for record in rows:
                out["present"][OWN + record[0]] = True
        else:
            foe_speed, own_speed = speed_range(foe, tail_opp), speed_range(own, tail_own)
            for row, mon, seen, vol_mask, is_tera, ex in rows:
                speed = speed_range(mon, tail_own if row < 6 else tail_opp)
                self._pokemon(out, row, mon, seen, foe if row < 6 else own,
                              speed, foe_speed if row < 6 else own_speed,
                              vol_mask=vol_mask, is_tera=is_tera, exact_stats=ex)

        for row, move in enumerate(moves):
            out["present"][MOVES + row] = True
            kind = move.get("move_type")
            hit = damage(move, own, foe)
            out["move_cat"][row] = [index("move", move["name"]), index("type", kind),
                                    index("category", move.get("category"))]
            out["move_num"][row] = [
                move.get("base_power", 0) / 200.0,
                move.get("accuracy", 1.0),
                move.get("priority", 0) / 5.0,
                move.get("current_pp", 0) / 64.0,
                pp_left(move),
                effectiveness(kind, foe) / 4.0,
                float(kind in real_types(own)),
                min(hit, 2.0),
                min(hit / max(foe.get("hp_pct", 1.0), 0.01), 2.0),
            ]

        # R2 compact k=4 event window (tokens 17..20)
        if not disable_events:
            ev_list = list(self.events)
            if extra_event is not None:
                ev_list = [extra_event, *ev_list[:EVENTS_V3 - 1]]
            for slot, ev in enumerate(ev_list[:EVENTS_V3]):
                out["present"][EVENT_START_V3 + slot] = True
                out["event_cat"][slot] = [
                    index("species", ev["our_species"]),
                    index(ev["our_act_kind"], ev["our_act_val"]),
                    index("species", ev["opp_species"]),
                    index(ev["opp_act_kind"], ev["opp_act_val"]),
                    index("type", ev["our_tera_type"]),
                    index("type", ev["opp_tera_type"]),
                ]
                out["event_num"][slot] = [
                    1.0,
                    (EVENTS_V3 - slot) / float(EVENTS_V3),
                    ev["our_was_switch"],
                    ev["opp_was_switch"],
                    ev["our_used_tera"],
                    ev["opp_used_tera"],
                ]

        out["mask"][:] = candidate_mask(state)
        return out

    @staticmethod
    def _pokemon(out, row, mon, seen, rival, speed, rival_speed, *, vol_mask=0, is_tera=False, exact_stats=None):
        out["present"][OWN + row] = True
        types = sorted(mon.get("types", "").split()) + ["notype", "notype"]
        out["mon_cat"][row] = [
            index("species", mon["name"]),
            index("item", mon.get("item")),
            index("ability", mon.get("ability")),
            index("type", types[0]),
            index("type", types[1]),
            index("type", mon.get("tera_type")),
            index("status", mon.get("status")),
            index("effect", mon.get("effect")),
        ]
        moves = sorted(mon.get("moves", []), key=lambda move: move["name"])[:4]
        out["mon_moves"][row, :len(moves)] = [index("move", move["name"]) for move in moves]
        left = [pp_left(move) for move in moves]
        health = mon.get("hp_pct", 0)
        danger = max((effectiveness(kind, mon) for kind in real_types(rival)), default=0)
        taken = max((damage(move, rival, mon) for move in rival.get("moves", [])), default=0)
        dealt = max((damage(move, mon, rival) for move in mon.get("moves", [])), default=0)

        vol_bits = [float((vol_mask >> bit) & 1) for bit in range(len(V3_VOLATILES))]
        if exact_stats:
            deltas = [
                (float(exact_stats[s]) - _baseline_stat(mon, s)) / 200.0
                if s in exact_stats and _baseline_stat(mon, s) > 0 else 0.0
                for s in STATS
            ]
        else:
            deltas = [0.0] * len(STATS)

        out["mon_num"][row] = [
            # Exact 29 V2 numerical features
            health, mon.get("lvl", 100) / 100.0, float(seen), float(health == 0),
            *(mon.get("base_" + name, 0) / 200.0 for name in STATS),
            *(mon.get(name + "_boost", 0) / 6.0 for name in BOOSTS),
            *(left + [0.0] * (4 - len(left))), len(moves) / 4.0,
            speed[0] / 500.0, speed[1] / 500.0, chance_faster(speed, rival_speed),
            danger / 4.0, min(taken, 2.0), min(taken / max(health, 0.01), 2.0), min(dealt, 2.0),
            # V3 additions (31): 24 multi-hot volatiles + 1 is_tera + 6 residual exact own-stat deltas
            *vol_bits,
            float(is_tera),
            *deltas,
        ]
