"""Turn a public replay into exactly what the live player would have seen, for both players.

A spectator log hides each player's own sets. `backfill.complete` fills them in (facts first, guesses second), and this
module then rebuilds the private requests and feeds them to `pool.Seat`, the same code that plays live.
The played action is only ever a label. If the rebuilt menu does not contain it, that decision is dropped.
"""
from collections import Counter
import re

import numpy as np

from showdown_transformer.training import backfill
from showdown_transformer.training.backfill import CONSECUTIVE, STATS, Lock, Unusable, exact_hp
from showdown_transformer.training.pool import KEYS, Seat
from showdown_transformer import vocabulary
from showdown_transformer.features import identifier
from showdown_transformer.observation import V3_MANIFEST, _rating_features
from showdown_transformer.sets import CHOICE_ITEMS, DATA
from showdown_transformer.tracker import perspective as P

COLOUR = re.compile(r"(/\d+)[gyr]\b")
HP = ("switch", "drag", "replace", "-damage", "-heal", "-sethp")
R = [V3_MANIFEST["field_num"].index(n) for n in ("rating_norm", "is_rated", "is_tournament")]


def set_rating(obs, rating, tournament=False):
    norm, rated, cup = _rating_features(rating, tournament)
    if rated:                               # the encoder's own scale stops at 1400, but most games are played below that
        norm = (min(max(float(rating), 1000.), 2100.) - 1400.) / 700.
    obs["field_num"][R] = norm, rated, cup


def clean(log):
    return [COLOUR.sub(r"\1", ln) for ln in P._filter_replay_lines(log)]


def ratings(log):
    """Each player's rating before the game, 0 if the log has none."""
    out = [0, 0]
    for ln in log.splitlines():
        if ln.startswith("|player|p"):
            p = ln.split("|")
            if len(p) > 5 and p[5].isdigit() and p[2] in ("p1", "p2"):
                out[int(p[2][1]) - 1] = int(p[5])
        elif ln == "|teampreview":
            break
    return out


def winner(log):
    """0 or 1, None for a tie; raises if the log has no result."""
    names = {}
    for ln in log.splitlines():
        p = ln.split("|")
        if len(p) < 2:
            continue
        if p[1] == "player" and len(p) > 3 and p[3]:
            names[identifier(p[3]) or p[3]] = int(p[2][1]) - 1
        elif p[1] == "win":
            if (identifier(p[2]) or p[2]) not in names or len(names) != 2:
                raise Unusable("winner")
            return names[identifier(p[2]) or p[2]]
        elif p[1] == "tie":
            return None
    raise Unusable("no_result")


class Own:
    """This player's private request, kept up to date from the public log."""

    def __init__(self, lines, seat, sets):
        self.id, self.sets = f"p{seat + 1}", sets
        self.details = [ln.split("|")[3] for ln in lines if ln.startswith(f"|poke|{self.id}|")]
        roster = [dict(species=d.split(",")[0]) for d in self.details]
        self.slot, named = {}, set()
        for ln in lines:                         # the player always knows nicknames and full forms, so read them ahead
            p = ln.split("|")
            if p[1] in ("switch", "drag", "replace") and p[2][:2] == self.id:
                name, j = p[2].split(":", 1)[1].strip(), P._find_mon_slot(roster, p[3])
                if j >= 0 and j not in named:
                    self.slot[name] = j
                    named.add(j)
                    self.details[j] = p[3].split(", tera:")[0]
        self.names = [next((n for n, j in self.slot.items() if j == i), None) for i in range(6)]
        for i, n in enumerate(self.names):
            if n is None:
                self.names[i] = n = self.details[i].split(",")[0].replace("-*", "") if self.details[i].split(",")[0] not in self.slot else f"slot{i}"
                self.slot.setdefault(n, i)
        self.hp, self.status = [s.max_hp for s in sets], [""] * 6
        self.item, self.ability = [identifier(s.item or "") for s in sets], [identifier(s.ability or "") for s in sets]
        self.used = [Counter() for _ in sets]
        self.active, self.tera = 0, None

    def exact(self, line):
        """Give this player's own HP in points, as the live server does."""
        p = line.split("|")
        if p[1] not in HP or p[2][:2] != self.id:
            return line
        at = 4 if p[1] in ("switch", "drag", "replace") else 3
        if len(p) > at and "/" in p[at]:
            j = self.slot.get(p[2].split(":", 1)[1].strip())
            now, rest = p[at].split("/", 1)
            if j is not None and rest.split(" ")[0] == "100":
                top = self.sets[j].max_hp
                p[at] = f"{exact_hp(float(now), top)}/{top}{rest[3:]}"
                return "|".join(p)
        return line

    def feed(self, line, foe_pressure=False):
        """`line` already went through `exact`."""
        p = line.split("|")
        if len(p) < 3 or p[2][:2] != self.id:
            return
        cmd, j = p[1], self.slot.get(p[2].split(":", 1)[-1].strip())
        if j is None:
            return
        arg = p[3] if len(p) > 3 else ""
        if cmd in ("switch", "drag"):
            old = self.active
            if old != j and self.hp[old] > 0:
                if self.ability[old] == "regenerator":
                    self.hp[old] = min(self.sets[old].max_hp, self.hp[old] + self.sets[old].max_hp // 3)
                if self.ability[old] == "naturalcure":
                    self.status[old] = ""
            self.ability[old] = identifier(self.sets[old].ability or "")
            self.active = j
        if cmd in HP:
            text = p[4] if cmd in ("switch", "drag", "replace") and len(p) > 4 else arg
            first, _, state = text.partition(" ")
            self.hp[j] = int(first.split("/")[0]) if first.split("/")[0].isdigit() else self.hp[j]
            self.status[j] = "" if state == "fnt" or self.hp[j] == 0 else state
        elif cmd == "faint":
            self.hp[j], self.status[j] = 0, ""
        elif cmd == "-status":
            self.status[j] = arg
        elif cmd == "-curestatus":
            self.status[j] = ""
        elif cmd == "-cureteam":
            self.status = [""] * 6
        elif cmd == "-item":
            self.item[j] = identifier(arg)
        elif cmd == "-enditem":
            self.item[j] = ""
        elif cmd == "-ability":
            self.ability[j] = identifier(arg)
        elif cmd == "-terastallize":
            self.tera = (j, arg)
        elif cmd == "detailschange":
            self.details[j] = arg.split(", tera:")[0]
        elif cmd == "move" and not any("[from]" in t for t in p[4:]):
            target = p[4] if len(p) > 4 else ""
            self.used[j][identifier(arg)] += 1 + (foe_pressure and target[:2] in ("p1", "p2") and target[:2] != self.id)

    def side(self):
        mons = []
        for i, s in enumerate(self.sets):
            tera = self.tera[1] if self.tera and self.tera[0] == i else ""
            state = f"{self.hp[i]}/{s.max_hp}" + (f" {self.status[i]}" if self.status[i] else "") if self.hp[i] > 0 else "0 fnt"
            mons.append(dict(ident=f"{self.id}: {self.names[i]}", details=self.details[i] + (f", tera:{tera}" if tera else ""),
                             condition=state, active=i == self.active, stats=dict(zip(STATS, map(int, s.stats))),
                             moves=[identifier(m["name"]) for m in s.moves], baseAbility=identifier(s.ability or ""), item=self.item[i],
                             pokeball="pokeball", ability=self.ability[i], commanding=False, reviving=False,
                             teraType=(s.tera or "").title(), terastallized=tera))
        return dict(name=f"Agent{self.id[1]}", id=self.id, pokemon=mons)

    def menu(self, view, lock):
        """The active Pokemon's moves, with the restrictions its player would have been shown."""
        s, j = self.sets[self.active], self.active
        effects = {identifier(e.name) for e in view.active_pokemon.effects} if view.active_pokemon else set()
        foe = view.opponent_active_pokemon
        sealed = set(foe.moves) if foe and "imprison" in {identifier(e.name) for e in foe.effects} else set()
        item, moves = self.item[j], []
        for m in s.moves:
            k = identifier(m["name"])
            entry = DATA.moves[k]
            top = entry["pp"] * 8 // 5 if entry["pp"] > 1 else 1
            pp, flags = max(0, top - self.used[j][k]), entry.get("flags", {})
            off = bool(pp == 0 or k == lock.disabled or k in sealed
                       or lock.choice and k != lock.choice and item in CHOICE_ITEMS
                       or lock.last and k != lock.last and "encore" in effects
                       or entry["category"] == "Status" and (item == "assaultvest" or "taunt" in effects)
                       or "healblock" in effects and "heal" in flags or "throatchop" in effects and "sound" in flags
                       or k in CONSECUTIVE and k == lock.fresh)
            moves.append(dict(move=m["name"], id=k, pp=pp, maxpp=top, target=entry.get("target", "normal"), disabled=off))
        if all(m["disabled"] for m in moves):
            return None                          # really a Struggle menu
        out = dict(moves=moves)
        if self.tera is None:
            out["canTerastallize"] = (s.tera or "").title()
        ghost = "GHOST" in {t.name for t in view.active_pokemon.types if t} if view.active_pokemon else False
        if effects & {"partiallytrapped", "trapped", "ingrain", "noretreat"} and not ghost and item != "shedshell":
            out["trapped"] = True
        return out


def plan(lines, seat):
    """Where this player had to decide, and what they visibly chose.

    Returns {line index: (kind, choice)}. A decision happens just before that line is read. Kinds are "move" and
    "switch"; a choice is ("move", id, tera), ("switch", details) or None when the log does not show it.
    """
    me, out = f"p{seat + 1}", {}
    down, after, acted, moved, popped, here = False, False, False, False, False, None
    tera, foe = False, f"p{2 - seat}"
    foes, foe_tera, foe_acted, pending = {}, False, False, None
    for i, ln in enumerate(lines):
        p = ln.split("|")
        cmd, who = p[1], p[2][:2] if len(p) > 2 else ""
        if cmd == "turn":
            pending = None
            here, after, acted, moved, popped, tera = i + 1, False, False, False, False, False
            foe_tera = foe_acted = False
            out[here] = ["move", None]
            foes[here] = None
        elif cmd == "upkeep":
            after = True
        elif cmd in ("win", "tie"):
            break
        elif cmd == "-terastallize":
            tera |= who == me
            foe_tera |= who == foe
        elif cmd == "-enditem" and who == me and "Eject" in ln:
            popped = True
        elif cmd == "faint":
            down |= who == me
            acted |= who == me
            foe_acted |= who == foe
        elif cmd == "cant":
            moved = True
            acted |= who == me
            foe_acted |= who == foe
        elif cmd == "move":
            moved = True
            if any("[from]" in t for t in p[4:]):
                if who == me and "lockedmove" in ln:
                    acted = True
                continue
            if who == me and not acted and here:
                acted = True
                if identifier(p[3]) in DATA.moves and identifier(p[3]) not in ("struggle", "recharge"):
                    out[here][1] = ("move", identifier(p[3]), tera)
            if who == foe and not foe_acted and here:
                foe_acted = True
                foes[here] = ("move", identifier(p[3]), foe_tera)
        elif cmd == "switch":
            at = i
            while at and P._pre_switch_side(lines[at - 1]) == who:
                at -= 1
            if who == me:
                chosen = ("switch", p[3])
                if here and not moved and not acted and not popped and not after:
                    out[here][1], acted = chosen, True
                elif here:
                    if at not in out and not (down and pending is not None):
                        out[at] = ["switch", chosen]
                    elif down and pending is not None:
                        out[pending][1] = chosen
                    acted = True
                down = False
                pending = None
            else:
                if after and down and pending is None:
                    pending = at                 # both replace at once: decide before seeing the other
                    out[at] = ["switch", None]
                if here and not moved and not foe_acted and not after:
                    foes[here] = ("switch", p[3])
                foe_acted = True
    return out, foes


def decode_seat(lines, seat, sets, locks, rating=None, tournament=False, counts=None, keep_all=False):
    counts = counts if counts is not None else Counter()
    own, q = Own(lines, seat, sets), Seat("replay", seat)
    q.logs += [f"|player|p{i}|Agent{i}||" for i in (1, 2)]      # the log filter drops names
    decisions, foes = plan(lines, seat)
    rows, turn, lock = [], 0, Lock()
    for i, raw in enumerate(lines + ["|end"]):
        if i in decisions:
            kind, choice = decisions[i]
            q.read()
            side = own.side()
            if kind == "move":
                menu = own.menu(q.view, lock)
                if menu is None:
                    counts["struggle"] += 1
                    menu = dict(moves=[dict(move="Struggle", id="struggle", pp=1, maxpp=1, target="normal", disabled=False)])
                request = dict(active=[menu], side=side)
            else:
                request = dict(forceSwitch=[True], side=side)
            q.view.parse_request(request)
            try:
                obs, choices = q.position(request)
            except (ValueError, StopIteration, KeyError) as e:
                counts[f"row_{type(e).__name__}"] += 1
                if keep_all:
                    raise
                obs = None
            if obs is not None:
                action = find(choice, choices, request, own) if choice else -1
                if keep_all or len(choices) > 1 and choice:
                    if choice and action < 0:
                        counts["label_conflict"] += 1
                    if keep_all or action >= 0:
                        if rating is not None:
                            set_rating(obs, rating, tournament)
                        sure = 1.
                        if kind == "move":
                            sure = max(1, len(sets[own.active].observed)) / 4
                        rows.append(dict(obs=obs, turns=len(q.turns), action=action, sure=sure, kind=kind,
                                         foe=foe_label(foes.get(i), q) if kind == "move" else (-1, 0, -1)))
                elif choice:
                    counts["one_option"] += 1
        if raw == "|end":
            break
        p = raw.split("|")
        if p[1] in ("win", "tie"):
            break
        elif p[1] == "turn":
            turn = int(p[2])
            lock = locks.get(turn, Lock())
        line = own.exact(raw)
        foe = q.view.opponent_active_pokemon if p[1] == "move" else None
        own.feed(line, bool(foe and foe.ability == "pressure"))
        q.logs.append(line)
        if p[1] == "move" or p[1] == "teampreview":
            q.read()
        if p[1] == "teampreview":
            q.view.parse_request(dict(teamPreview=True, side=own.side()))
        if p[1] == "move" and p[2][:2] == own.id and "Revival Blessing" in p[3]:
            counts["revival"] += 1               # its request lists fainted Pokemon: stop here and keep what came before
            break
    if not rows:
        return None
    cat, num = q.turns.arrays()
    n = rows[-1]["turns"]
    return dict(obs={k: np.stack([r["obs"][k] for r in rows]) for k in KEYS}, cat=cat[:n], num=num[:n],
                count=np.array([r["turns"] for r in rows], np.int16), action=np.array([r["action"] for r in rows], np.int8),
                sure=np.array([r["sure"] for r in rows], np.float32), foe=np.array([r["foe"] for r in rows], np.int16),
                forced=np.array([r["kind"] == "switch" for r in rows]))


def find(choice, choices, request, own):
    """The action index of a visible choice, or -1 when the menu does not contain it."""
    if choice[0] == "move":
        moves = request["active"][0]["moves"] if "active" in request else []
        k = next((i + 1 for i, m in enumerate(moves) if m["id"] == choice[1]), None)
        order = f"move {k}" + (" terastallize" if choice[2] else "")
    else:
        roster = [dict(species=d.split(",")[0]) for d in own.details]
        order = f"switch {P._find_mon_slot(roster, choice[1]) + 1}"
    return next((a for a, o in choices.items() if o == order), -1)


def foe_label(choice, q):
    """The opponent's next action: (0 stay or 1-5 bench slot, move id, used Tera), -1/0/-1 where unknown."""
    if not choice or not q.encoder.previous:
        return -1, 0, -1
    if choice[0] == "move":
        v = vocabulary.index("move", choice[1])
        return 0, v if v > 1 else 0, int(choice[2])
    here = q.encoder.previous[0]
    bench = [n for n in sorted(p.base_species for p in q.view.teampreview_opponent_team) if n != here][:5]
    name = identifier(choice[1].split(",")[0])
    base = identifier(DATA.pokedex.get(name, {}).get("baseSpecies", name))
    return next(((i, 0, 0) for i, n in enumerate(bench, 1) if n in (name, base)), (-1, 0, -1))


def decode(rec, counts=None):
    """Both players' decisions from one replay: a list of seat dicts with outcome, rating and weight added."""
    counts = counts if counts is not None else Counter()
    lines = clean(rec["log"])
    won, rated = winner(rec["log"]), ratings(rec["log"])
    tournament = str(rec["id"]).startswith("smogtours")
    out = []
    for seat in (0, 1):
        try:
            sets, locks = backfill.complete(lines, seat, rec["id"])
            d = decode_seat(lines, seat, sets, locks, rated[seat], tournament, counts)
        except Unusable as why:
            counts[f"seat_{why}"] += 1
            continue
        except Exception as e:
            counts[f"error_{type(e).__name__}"] += 1
            continue
        if d is None:
            counts["seat_empty"] += 1
            continue
        d["outcome"] = 0. if won is None else 1. if won == seat else -1.
        d["rating"] = rated[seat]
        worth = 2. if tournament or rated[seat] >= 1700 else 1. if rated[seat] >= 1400 else .5
        d["weight"] = d["sure"] * worth
        counts["decisions"] += len(d["action"])
        out.append(d)
    return out
