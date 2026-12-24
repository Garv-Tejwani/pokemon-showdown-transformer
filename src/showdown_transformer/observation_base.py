"""Version 2 observation, including memory of everything the opponent has revealed.

One Encoder follows one player through one battle. Replays and live battles both feed it
the same state dictionaries in order, so memory is built identically in both.
"""

import numpy as np

from showdown_transformer.features import candidate_mask, sorted_options
from showdown_transformer.mechanics import chance_faster, damage, effectiveness, real_types, species_data, speed_range
from showdown_transformer.vocabulary import index

VERSION = 2
HAZARDS = ("stealthrock", "spikes", "toxicspikes", "stickyweb")
BOOSTS = ("atk", "spa", "def", "spd", "spe", "accuracy", "evasion")
STATS = ("atk", "spa", "def", "spd", "spe", "hp")
# Pokémon rows: own active, five switches, opponent active, five other opponents.
OWN, OPPONENT, MOVES = 1, 7, 13
TOKENS = 17
SHAPES = {"field_cat": ((6,), np.int16), "field_num": ((12,), np.float16),
          "mon_cat": ((12, 8), np.int16), "mon_moves": ((12, 4), np.int16), "mon_num": ((12, 29), np.float16),
          "move_cat": ((4, 3), np.int16), "move_num": ((4, 9), np.float16),
          "present": ((TOKENS,), np.bool_), "mask": ((13,), np.bool_)}


def pp_left(move):
    """Some reconstructed one-PP moves report more than their maximum."""
    return min(move.get("current_pp", 0) / max(move.get("max_pp", 1), 1), 1)


class Encoder:
    def __init__(self):
        self.opponents = {}          # preview name -> last known public record
        self.hazards = {"player": set(), "opponent": set()}
        self.previous = None         # (active preview name, opponents remaining)

    def _key(self, state):
        mon, roster = state["opponent_active_pokemon"], state["opponent_teampreview"]
        for name in (mon.get("name"), mon.get("base_species")):
            if name in roster:
                return name
        return mon.get("name")

    def observe(self, state):
        """Update memory from what is visible now. Called for every state, labelled or not."""
        mon = state.get("opponent_active_pokemon")
        remaining = state["opponents_remaining"]
        key = self._key(state) if mon else None
        fainted = state.get("opponent_fainted")
        if fainted is not None:
            # A live battle announces every faint, so there is nothing to guess.
            for name, record in self.opponents.items():
                if record["hp_pct"] == 0 and name not in fainted:
                    record.update(hp_pct=0.5, status="nostatus")  # Revival Blessing.
            for name, record in fainted.items():
                self.opponents[name] = {**record, "hp_pct": 0, "status": "fnt"}
        elif self.previous:
            # Replays only give the number left, so the one that fainted has to be inferred. A Pokémon that
            # switched in and fainted within one turn is blamed on the one it replaced.
            old_key, old_remaining = self.previous
            losses = old_remaining - remaining - int(bool(mon) and mon["hp_pct"] == 0)
            if losses > 0 and old_key != key and old_key in self.opponents:
                # It was active, the opponent lost a Pokémon, and it is gone.
                self.opponents[old_key].update(hp_pct=0, status="fnt")
        if mon:
            self.opponents[key] = dict(mon)
        self.previous = (key, remaining)
        for side, seen in self.hazards.items():
            shown = state[side + "_conditions"]
            # Only one condition is recorded at a time. "None" proves the side is clear.
            if shown == "noconditions":
                seen.clear()
            elif shown in HAZARDS:
                seen.add(shown)

    def opponent_team(self, state):
        """Active first, then the rest of the roster with everything seen so far."""
        active = self._key(state) if state.get("opponent_active_pokemon") else None
        team = [(state.get("opponent_active_pokemon"), True)]
        for name in sorted(state["opponent_teampreview"]):
            if name == active:
                continue
            if name in self.opponents:
                record = {key: value for key, value in self.opponents[name].items()
                          if not key.endswith("_boost")}
                record["effect"] = "noeffect"
                team.append((record, True))
            else:
                team.append(({"name": name, "hp_pct": 1.0, "item": "unknownitem", "ability": "unknownability",
                              "status": "nostatus", "effect": "noeffect", "tera_type": "notype",
                              "lvl": 100, "moves": [], **species_data(name)}, False))
        return team[:6]

    def encode(self, state):
        self.observe(state)
        return self.arrays(state)

    def arrays(self, state):
        out = {key: np.zeros(shape, dtype=kind) for key, (shape, kind) in SHAPES.items()}
        moves, switches = sorted_options(state)
        own = state.get("player_active_pokemon") or {}
        opponents = self.opponent_team(state)
        foe = opponents[0][0] or {}
        tail = {side: state[side + "_conditions"] == "tailwind" for side in ("player", "opponent")}

        out["present"][0] = True
        out["field_cat"][:] = [index("weather", state["weather"]), index("field", state["battle_field"]),
                               index("side", state["player_conditions"]),
                               index("side", state["opponent_conditions"]),
                               index("move", state["player_prev_move"].get("name", "nomove")),
                               index("move", state["opponent_prev_move"].get("name", "nomove"))]
        alive = sum(mon.get("hp_pct", 0) > 0 for mon in [own, *switches])
        out["field_num"][:] = [state["opponents_remaining"] / 6, alive / 6, state["forced_switch"], state["can_tera"],
                               *(name in self.hazards[side] for side in ("player", "opponent") for name in HAZARDS)]

        foe_speed, own_speed = speed_range(foe, tail["opponent"]), speed_range(own, tail["player"])
        for row, mon in enumerate([own, *switches]):
            if mon:
                self._pokemon(out, row, mon, True, foe, speed_range(mon, tail["player"]), foe_speed)
        for row, (mon, seen) in enumerate(opponents, start=6):
            if mon:
                self._pokemon(out, row, mon, seen, own, speed_range(mon, tail["opponent"]), own_speed)
        for row, move in enumerate(moves):
            out["present"][MOVES + row] = True
            kind = move.get("move_type")
            hit = damage(move, own, foe)
            out["move_cat"][row] = [index("move", move["name"]), index("type", kind),
                                    index("category", move.get("category"))]
            out["move_num"][row] = [move.get("base_power", 0) / 200, move.get("accuracy", 1),
                                    move.get("priority", 0) / 5, move.get("current_pp", 0) / 64,
                                    pp_left(move),
                                    effectiveness(kind, foe) / 4, kind in real_types(own), min(hit, 2),
                                    min(hit / max(foe.get("hp_pct", 1), 0.01), 2)]
        out["mask"][:] = candidate_mask(state)
        return out

    @staticmethod
    def _pokemon(out, row, mon, seen, rival, speed, rival_speed):
        """`rival` is the opposing active Pokémon, so threat features answer "what if this one is in?"."""
        out["present"][OWN + row] = True
        types = sorted(mon.get("types", "").split()) + ["notype", "notype"]
        out["mon_cat"][row] = [index("species", mon["name"]), index("item", mon.get("item")),
                               index("ability", mon.get("ability")), index("type", types[0]), index("type", types[1]),
                               index("type", mon.get("tera_type")), index("status", mon.get("status")),
                               index("effect", mon.get("effect"))]
        moves = sorted(mon.get("moves", []), key=lambda move: move["name"])[:4]
        out["mon_moves"][row, :len(moves)] = [index("move", move["name"]) for move in moves]
        left = [pp_left(move) for move in moves]
        health = mon.get("hp_pct", 0)
        danger = max((effectiveness(kind, mon) for kind in real_types(rival)), default=0)
        taken = max((damage(move, rival, mon) for move in rival.get("moves", [])), default=0)
        dealt = max((damage(move, mon, rival) for move in mon.get("moves", [])), default=0)
        out["mon_num"][row] = [health, mon.get("lvl", 100) / 100, seen, health == 0,
                               *(mon.get("base_" + name, 0) / 200 for name in STATS),
                               *(mon.get(name + "_boost", 0) / 6 for name in BOOSTS),
                               *(left + [0] * (4 - len(left))), len(moves) / 4,
                               speed[0] / 500, speed[1] / 500, chance_faster(speed, rival_speed),
                               danger / 4, min(taken, 2), min(taken / max(health, 0.01), 2), min(dealt, 2)]
