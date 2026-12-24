"""Rebuild a replay player's own private view: observed facts first, usage-based guesses second.

A spectator log hides what the player knew about their own team. This module scans the WHOLE log
for one seat's own reveals, completes the sets with SetGuesser, and shows the result to that same
seat at every decision. The other seat only ever sees the ordinary public view.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import json
import math
import random
import re

from pikapro.rl import ChannelSession

from showdown_transformer.sets import DATA, ClueTracker, SetGuesser, spread, stats
from showdown_transformer.tracker import perspective as P

STATS = ("atk", "def", "spa", "spd", "spe")
# An item arriving this way was not on the Pokemon at team preview.
GAINED = ("trick", "switcheroo", "thief", "covet", "bestow", "recycle", "fling",
          "magician", "pickpocket", "harvest", "pickup", "symbiosis")
CONSECUTIVE = {"gigatonhammer", "bloodmoon"}
key = P.normalize_key


class Unusable(ValueError):
    """This seat's reveals are ambiguous, so leave its games on the public path."""


@lru_cache(maxsize=1)
def guesser():
    return SetGuesser()


@dataclass
class Own:
    detail: str
    moves: list = field(default_factory=list)   # observed, in order of first use
    item: str | None = None
    ability: str | None = None
    tera: str | None = None
    item_changed: bool = False


@dataclass
class Lock:
    """Public facts at the start of a turn that restrict the active Pokemon's menu."""
    last: str | None = None      # last own-choice move since entering
    disabled: str | None = None
    transformed: bool = False
    fresh: str | None = None     # used on the immediately preceding turn
    choice: str | None = None    # last move used while holding the current item


def _source(parts):
    for tok in parts[4:]:
        if tok.startswith("[from]"):
            return tok[6:].strip()
    return ""


def scan(lines, seat):
    """Observed own sets by roster slot, plus menu locks keyed by turn."""
    side = f"p{seat + 1}"
    team = [Own(ln.split("|")[3]) for ln in lines if ln.startswith(f"|poke|{side}|")]
    if len(team) != 6:
        raise Unusable("roster")
    if any("Zoroark" in m.detail or "Zorua" in m.detail for m in team):
        raise Unusable("illusion")
    roster = [dict(species=m.detail.split(",")[0]) for m in team]
    active = {}                                   # ident ("p1a: Name") -> roster slot
    lock, locks, current, swapped = Lock(), {}, None, None

    def owner(ident):
        name = ident.split(":", 1)[-1].strip()
        return team[active[name]] if ident[:2] == side and name in active else None

    def legal_abilities(mon):
        names = [key(mon.detail.split(",")[0])]
        entry = DATA.pokedex.get(names[0].replace("*", ""), {})
        forms = [entry, *(DATA.pokedex.get(key(f), {}) for f in entry.get("otherFormes", ()))]
        return {key(a) for f in forms for a in f.get("abilities", {}).values()}

    def see_ability(mon, name):
        name = key(name)
        if name.startswith(("embodyaspect", "terashell", "teraformzero")):
            return                               # gained by Terastallizing, not brought
        if mon and mon.ability is None and name in legal_abilities(mon):
            mon.ability = name

    def see_item(mon, name):
        if mon and mon.item is None and not mon.item_changed and key(name):
            mon.item = key(name)

    for ln in lines[lines.index("|teampreview") + 1:]:
        parts = ln.split("|")
        cmd = parts[1] if len(parts) > 1 else ""
        if cmd == "turn":
            locks[int(parts[2])] = replace(lock)
            lock.fresh = None
            continue
        if cmd in ("-weather", "-fieldstart") and "ability: " in ln and "[of] " in ln:
            see_ability(owner(ln.split("[of] ")[1].split("|")[0]), ln.split("ability: ")[1].split("|")[0])
        if len(parts) < 3 or parts[2][:2] not in ("p1", "p2"):
            continue
        ident, own = parts[2], parts[2][:2] == side
        source, arg = _source(parts), parts[3] if len(parts) > 3 else ""
        of = next((t[4:].strip() for t in parts[4:] if t.startswith("[of]")), "")
        if cmd in ("switch", "drag", "replace"):
            if own:
                j = P._find_mon_slot(roster, arg)
                if j < 0:
                    raise Unusable("species")
                name = ident.split(":", 1)[-1].strip()
                if active.setdefault(name, j) != j:
                    raise Unusable("nickname")
                if "*" in team[j].detail:
                    team[j].detail = arg
                lock, current = Lock(), j
            continue
        mon = owner(ident)
        if cmd == "move":
            swapped = None
        if cmd == "move" and own:
            move = key(arg)
            if not source and move not in ("struggle", "recharge"):
                lock.last = lock.fresh = lock.choice = move
                if mon and not lock.transformed and move in DATA.moves and move not in mon.moves:
                    mon.moves.append(move)
            continue
        if cmd == "-transform" and own:
            lock.transformed = True
        elif cmd == "-terastallize" and mon:
            mon.tera = key(arg)
        elif cmd == "-start" and own and key(arg.removeprefix("move: ")) == "disable" and len(parts) > 4:
            lock.disabled = key(parts[4])
        elif cmd == "-end" and own and key(arg.removeprefix("move: ")) == "disable":
            lock.disabled = None

        if cmd in ("-item", "-enditem"):
            how = key(source.split(":")[-1])
            if cmd == "-item" and how in GAINED and own:
                lock.choice = None               # a new Choice item locks from its next move
            if cmd == "-item" and how in GAINED:
                if how in ("trick", "switcheroo") and not own:
                    # The foe now holds whatever our active Pokemon brought.
                    giver = team[current] if current is not None else None
                    if giver and giver.item is None and (not giver.item_changed or giver is swapped):
                        giver.item = key(arg)
                    if giver:
                        giver.item_changed = True
                elif mon:
                    # The log may announce our new item before it shows where the old one went.
                    swapped = mon if how in ("trick", "switcheroo") and not mon.item_changed else None
                    mon.item_changed = True
            else:
                see_item(mon, arg)
                if cmd == "-enditem" and mon:
                    mon.item_changed = True
        if cmd == "-ability" and "Trace" not in source and "move:" not in source:
            see_ability(mon, arg)
        elif arg.startswith("ability: "):
            see_ability(mon, arg[9:])
        elif arg.startswith("item: "):
            see_item(mon, arg[6:])
        # Healing, immunity and blocks belong to the target. Other effects belong to [of].
        holder = mon if cmd in ("-heal", "-immune", "-fail", "-block") or not of else owner(of)
        if source.startswith("ability: "):
            see_ability(holder, source[9:])
        elif source.startswith("item: "):
            see_item(holder, source[6:])
    if any(len(m.moves) > 4 for m in team):
        raise Unusable("moves")
    return team, locks


@dataclass
class Set_:
    moves: list          # display dicts from the simulator's own request parser
    observed: set        # move keys the player really used
    item: str
    ability: str
    tera: str
    stats: list
    max_hp: int
    item_seen: bool


def complete(lines, seat, seed):
    """Fill gaps deterministically. The menu order carries no information about later choices."""
    team, locks = scan(lines, seat)
    rng = random.Random(f"{seed}|{seat}")
    clues = ClueTracker()
    segment = []
    for ln in lines:                             # one update per turn, as in live play
        segment.append(re.sub(r"(/\d+)[gyr]\b", r"\1", ln))   # older logs colour HP: 48/100y
        if ln.startswith("|turn|"):
            clues.update_from_logs(segment, f"p{2 - seat}")
            segment = []
    clues.update_from_logs(segment, f"p{2 - seat}")

    request, chosen = [], []
    for mon in team:
        species = key(mon.detail.split(",")[0]).replace("*", "")
        if species not in DATA.pokedex:
            raise Unusable("species")
        base = key(DATA.pokedex[species].get("baseSpecies", species))
        clue = clues.get(species, base)
        guess = guesser().sample([species, base], rng, moves=mon.moves, item=mon.item,
                                 ability=mon.ability, tera=mon.tera, clues=clue)
        moves = list(dict.fromkeys([*mon.moves, *guess["moves"]]))[:4]
        if len(moves) != 4 and species != "ditto":
            raise Unusable("short_set")
        rng.shuffle(moves)
        item = guess["item"] if guess["item"] not in (None, "none", "noitem") else ""
        nature, evs = spread(species, item, moves, rng, clue)
        level = next((int(t[1:]) for t in mon.detail.split(", ") if t[:1] == "L" and t[1:].isdigit()), 100)
        values = stats(species, nature, evs, level)
        chosen.append((mon, values))
        request.append(dict(ident=f"p1: {mon.detail.split(',')[0]}", details=mon.detail.replace("-*", ""),
                            condition=f"{values['hp']}/{values['hp']}", active=not request,
                            stats={s: values[s] for s in STATS}, moves=moves, item=item,
                            baseAbility=guess["ability"] or "", ability=guess["ability"] or "",
                            pokeball="pokeball", teraType=(guess["tera"] or "").title(), terastallized=""))
    # Let the simulator parse the set, so names, types and targets match live requests exactly.
    session = ChannelSession("gen9ou")
    session.feed_many(["|player|p1|a||", "|player|p2|b||", "|gen|9", "|tier|[Gen 9] OU", "|clearpoke",
                       *(f"|poke|p1|{r['details']}|" for r in request),
                       *(f"|poke|p2|{r['details']}|" for r in request), "|teampreview"])
    session.feed("|request|" + json.dumps(dict(teamPreview=True, side=dict(name="a", id="p1", pokemon=request))))
    view = session._s._view()["mons"][0]
    if session.unknown_names or session.error or any(m is None or m["stats"] is None for m in view):
        raise Unusable("parse")
    sets = [Set_(m["moves"], set(mon.moves), m["item"], m["ability"], m["tera_type"], list(m["stats"]),
                 values["hp"], mon.item is not None) for m, (mon, values) in zip(view, chosen, strict=True)]
    return sets, locks


def exact_hp(percent, top):
    """Showdown rounds HP up to a whole percent, so use the middle of the interval."""
    if percent <= 0 or percent >= 100:
        return top if percent > 0 else 0
    return min(top - 1, max(1, math.floor((percent - .5) * top / 100)))
