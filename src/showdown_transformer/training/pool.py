"""Many battles at once. Worker processes run battles and build inputs; this process batches every decision on the GPU.

A game is a dict: id, teams (two texts), seed (four integers), nets (who plays each seat), greedy and record (per seat).
Leads come from the network called `base` unless the game names other networks in `leads` (per seat).
When such a network learns, forget its old leads with Pool.forget().
"""
from collections import deque
import logging
import multiprocessing as mp
from multiprocessing.connection import wait
import random
import time

import numpy as np

MAX_TURNS = 250
KEYS = ("field_cat", "field_num", "mon_cat", "mon_moves", "mon_num", "move_cat", "move_num", "event_cat", "event_num", "present", "mask")


# ------------------------------------------------------------------------------------------------ in the workers

class NeedValues(Exception):
    pass


class LeadValues:
    """Stands in for the network inside choose_lead: first collects the positions, then supplies their values."""
    training = False

    def __init__(self, factory, values=None):
        self.encoder_factory, self.values = factory, values

    def __call__(self, batch):
        if self.values is None:
            raise NeedValues({k: v.numpy() for k, v in batch.items()})
        import torch
        return None, torch.as_tensor(self.values)

    @staticmethod
    def value_scalar(v):
        return v


class Seat:
    """One player: reads the battle log and builds the network inputs. Live play, self-play and replay training all use this class."""

    def __init__(self, name, seat):
        from poke_env.battle import Battle
        from showdown_transformer.observation import EncoderV3
        from showdown_transformer.history import TurnLog
        quiet = logging.getLogger("showdown_transformer")
        quiet.setLevel(logging.CRITICAL)
        self.view = Battle(name, f"Agent{seat + 1}", quiet, gen=9, save_replays=False)
        self.encoder, self.previous, self.turns = EncoderV3(), {}, TurnLog(seat)
        self.logs, self.steps = [], []

    def read(self):
        from showdown_transformer.features import identifier
        for line in self.logs:
            if not line.startswith("|"):
                continue
            p = line.split("|")
            if len(p) < 2 or p[1] in ("", "N", "t:", "j", "l", "raw", "html", "uhtml", "inactive"):
                continue
            if len(p) > 3 and p[1] == "move":
                self.previous[p[2][:2]] = {"name": identifier(p[3])}
            self.turns.feed(line)
            try:
                self.view.parse_message(p)
            except Exception:                       # poke-env does not know every message
                pass
        self.logs = []

    def position(self, request):
        from showdown_transformer.battle_state import request_choices, state_from_battle
        state = state_from_battle(self.view, previous=self.previous, request=request)
        choices = request_choices(self.view, state, request)
        obs = self.encoder.encode(state)
        obs["mask"][:] = False
        obs["mask"][list(choices)] = True
        return obs, choices


class Match:
    def __init__(self, spec):
        from showdown_transformer.tracker.engine import RustBattle
        self.spec = spec
        self.battle = RustBattle(spec["teams"], tuple(spec["seed"]))
        self.delta = self.battle.initial_delta()
        self.seats = [Seat(f"pool-{spec['id']}", s) for s in (0, 1)]
        self.rng = random.Random(f"{spec['seed']}-{spec['id']}")
        self.fixed, self.orders, self.due, self.rounds = [False, False], [None, None], [], 0

    def lead_net(self, s):
        return self.spec["leads"][s] if self.spec.get("leads") else "base"

    def ask(self, leads):
        """Positions that need the network, as (seat, observation, choices or None for a lead)."""
        from showdown_transformer.lead import choose_lead
        self.orders, self.due = [None, None], []
        for s, seat in enumerate(self.seats):
            seat.logs.extend(self.delta.logs_by_side[s])
            request = self.delta.requests[s]
            if not request:
                continue
            again, self.fixed[s] = self.fixed[s], False
            seat.read()
            if request.get("wait"):
                continue
            seat.view.parse_request(request)
            if request.get("teamPreview"):
                who = self.lead_net(s)
                key = hash((self.spec["teams"][s], self.spec["teams"][1 - s], *(() if who == "base" else (who,))))
                if key not in leads:
                    try:
                        choose_lead(seat.view, LeadValues(type(seat.encoder)))
                    except NeedValues as need:
                        self.due.append((s, need.args[0], key))
                        continue
                self.orders[s] = leads[key]
                continue
            if again and seat.steps and seat.steps[-1]["open"]:
                seat.steps.pop()                    # that choice was refused, so it never happened
            obs, choices = seat.position(request)
            if len(choices) == 1:                   # nothing to decide or to learn
                self.orders[s] = next(iter(choices.values()))
                if seat.steps:
                    seat.steps[-1]["open"] = False
                continue
            self.due.append((s, obs, choices))
        return self.due

    def answer(self, s, obs, choices, lp, value):
        greedy = self.spec["greedy"][s]
        if greedy:
            a = int(np.argmax(np.where(obs["mask"], lp, -np.inf)))
        else:
            p = np.where(obs["mask"], np.exp(lp.astype(np.float64)), 0.)
            a = int(np.searchsorted(np.cumsum(p / p.sum()), self.rng.random(), side="right"))
            if a >= 13 or not obs["mask"][a]:
                a = int(np.flatnonzero(obs["mask"])[-1])
        self.orders[s] = choices[a]
        seat = self.seats[s]
        if self.spec["record"][s]:
            if seat.steps:
                seat.steps[-1]["open"] = False
            seat.steps.append(dict(obs=obs, turns=len(seat.turns), action=a, logp=float(lp[a]), value=float(value), open=True))

    def step(self):
        """Play the round. True once the game is finished or given up."""
        self.rounds += 1
        if self.orders == [None, None]:
            return True
        self.delta = self.battle.step(self.orders)
        for s in self.delta.corrected_seats:
            self.fixed[s] = True
        return self.delta.over or self.delta.turn >= MAX_TURNS or self.rounds > 4 * MAX_TURNS

    def result(self):
        d = self.delta
        score = None if not d.over else .5 if d.winner is None else float(d.winner == 0)
        out = dict(id=self.spec["id"], score=score, turns=d.turn, seats=[None, None])
        for s, seat in enumerate(self.seats):
            if self.spec["record"][s] and seat.steps:
                cat, num = seat.turns.arrays()
                n, steps = seat.steps[-1]["turns"], seat.steps
                out["seats"][s] = dict(obs={k: np.stack([x["obs"][k] for x in steps]) for k in KEYS}, cat=cat[:n], num=num[:n],
                                       count=np.array([x["turns"] for x in steps]), action=np.array([x["action"] for x in steps]),
                                       logp=np.array([x["logp"] for x in steps], np.float32), value=np.array([x["value"] for x in steps], np.float32))
        return out


def pack(due):
    """One batch from every waiting decision. Turn records are sent once per player."""
    obs, nets, start, count, cats, nums, at = [], [], [], [], [], [], 0
    for m, s, o, choices in due:
        cat, num = m.seats[s].turns.arrays()
        lead = not isinstance(choices, dict)
        rows = len(o["mask"]) if lead else 1
        obs.append({k: o[k] if lead else o[k][None] for k in KEYS})
        nets += [m.lead_net(s) if lead else m.spec["nets"][s]] * rows
        start += [at] * rows
        count += [0 if lead else len(cat)] * rows
        cats.append(cat)
        nums.append(num)
        at += len(cat)
    return dict({k: np.concatenate([o[k] for o in obs]) for k in KEYS}, turns_cat=np.concatenate(cats), turns_num=np.concatenate(nums),
                turn_start=np.array(start), turn_count=np.array(count)), nets


def work(pipe, width):
    import torch
    from showdown_transformer.lead import choose_lead
    torch.set_num_threads(1)
    leads, live, specs = {}, [], deque()
    try:
        while True:
            new, known = pipe.recv()                # new games, and leads other workers have worked out
            if new is None:
                return
            if known is None:                       # a network changed: its old leads no longer hold
                leads.clear()
                continue
            leads.update(known)
            specs.extend(new)
            finished, found = [], {}
            while specs or live:
                while specs and len(live) < width:
                    live.append(Match(specs.popleft()))
                due = [(m, *d) for m in live for d in m.ask(leads)]
                if due:
                    batch, nets = pack(due)
                    pipe.send(("ask", batch, nets, finished, found, max(0, width - len(specs)) if len(specs) < 2 else 0))
                    finished, found = [], {}
                    lp, value, more, known = pipe.recv()
                    leads.update(known)
                    specs.extend(more)
                    at = 0
                    for m, s, o, choices in due:
                        if isinstance(choices, dict):
                            m.answer(s, o, choices, lp[at], value[at])
                            at += 1
                        else:
                            n = len(o["mask"])
                            command, info = choose_lead(m.seats[s].view, LeadValues(type(m.seats[s].encoder), value[at:at + n]))
                            if info["fallback"]:
                                raise RuntimeError("No lead")
                            leads[choices] = found[choices] = m.orders[s] = command.removeprefix("/")
                            at += n
                still = []
                for m in live:
                    if m.step():
                        finished.append(m.result())
                    else:
                        still.append(m)
                live = still
            pipe.send(("done", finished, found))
    except EOFError:
        pass
    except Exception:
        import traceback
        pipe.send(("error", traceback.format_exc()))


# ------------------------------------------------------------------------------------------------ in this process

class Pool:
    def __init__(self, device, workers=8, width=32):
        import os
        import torch
        self.device, self.width = torch.device(device), width
        os.environ["PYTHONHASHSEED"] = "0"          # so that workers agree on lead keys
        os.environ["OMP_NUM_THREADS"] = "1"
        ctx = mp.get_context("spawn")
        self.pipes, self.procs = [], []
        for _ in range(workers):
            ours, theirs = ctx.Pipe()
            p = ctx.Process(target=work, args=(theirs, width), daemon=True)
            p.start()
            theirs.close()
            self.pipes.append(ours)
            self.procs.append(p)
        self.leads, self.told = {}, [0] * workers   # leads in the order found, and how many each worker knows
        self.timing = {}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for p in self.pipes:
            try:
                p.send((None, {}))
                p.close()
            except OSError:
                pass
        for p in self.procs:
            p.join(5)
            if p.is_alive():
                p.terminate()

    def forget(self):
        """Drop every remembered lead. Call between runs, after a network that picks its own leads has changed."""
        self.leads, self.told = {}, [0] * len(self.pipes)
        for p in self.pipes:
            p.send(([], None))

    def news(self, i):
        fresh = list(self.leads.items())[self.told[i]:]
        self.told[i] = len(self.leads)
        return dict(fresh)

    def infer(self, nets, asks):
        """One batch per network, over everything the ready workers asked."""
        import torch
        from showdown_transformer.training.batching import upload
        who, shift, turns = np.concatenate([a[1] for a in asks]), 0, 0
        starts = []
        for batch, _ in asks:
            starts.append(batch["turn_start"] + turns)
            turns += len(batch["turns_cat"])
        merged = {k: np.concatenate([a[0][k] for a in asks]) for k in asks[0][0] if k != "turn_start"}
        merged["turn_start"] = np.concatenate(starts)
        names = [n for n in nets if (who == n).any()]
        if set(who) - set(names):
            raise KeyError(set(who) - set(names))
        order = np.concatenate([np.flatnonzero(who == n) for n in names])
        rows = {k: v[order] for k, v in merged.items() if not k.startswith("turns_")}
        longest = [int(rows["turn_count"][a:b].max()) for a, b in self.cuts(who, names)]
        sent = upload(dict(rows, turns_cat=merged["turns_cat"], turns_num=merged["turns_num"]), self.device)
        out = []
        with torch.no_grad():
            for n, (a, b), far in zip(names, self.cuts(who, names), longest):
                part = {k: v if k.startswith("turns_") else v[a:b] for k, v in sent.items()}
                logits, value = nets[n].heads(dict(part, turn_longest=far))
                out.append(torch.cat((logits.log_softmax(-1), nets[n].value_scalar(value)[:, None]), 1))
            got = torch.cat(out).cpu().numpy()
        back = np.empty_like(got)
        back[order] = got
        for batch, _ in asks:
            n = len(batch["mask"])
            yield back[shift:shift + n, :13], back[shift:shift + n, 13]
            shift += n

    @staticmethod
    def cuts(who, names):
        at = 0
        for n in names:
            size = int((who == n).sum())
            yield at, at + size
            at += size

    def run(self, nets, games):
        """Play all games and return them in order. `nets` maps names to networks and must include `base`."""
        t0, gpu, idle, batches, rows = time.monotonic(), 0., 0., 0, 0
        todo, done, busy = deque(games), {}, set()
        for i, pipe in enumerate(self.pipes):       # deal a first hand to everyone; the rest is handed out on demand
            hand = [todo.popleft() for _ in range(min(self.width, -(-len(todo) // (len(self.pipes) - i))))]
            if hand:
                pipe.send((hand, self.news(i)))
                busy.add(i)
        where = {id(p): i for i, p in enumerate(self.pipes)}
        waiting = []
        while busy:
            quiet = [self.pipes[i] for i in busy if i not in {j for j, _ in waiting}]
            t = time.monotonic()
            for pipe in wait(quiet):
                i, message = where[id(pipe)], pipe.recv()
                if message[0] == "error":
                    raise RuntimeError(message[1])
                finished, found = (message[3], message[4]) if message[0] == "ask" else message[1:]
                done.update((g["id"], g) for g in finished)
                self.leads.update(found)
                if message[0] == "ask":
                    waiting.append((i, message))
                elif todo:                          # it ran dry while others were busy
                    pipe.send(([todo.popleft() for _ in range(min(self.width, len(todo)))], self.news(i)))
                else:
                    busy.discard(i)
            idle += time.monotonic() - t
            if waiting and len(waiting) >= max(1, len(busy) // 2):
                t = time.monotonic()
                for (i, message), (lp, value) in zip(waiting, self.infer(nets, [m[1:3] for _, m in waiting])):
                    share = min(message[5], -(-len(todo) // max(1, len(busy))), 4)
                    self.pipes[i].send((lp, value, [todo.popleft() for _ in range(share)], self.news(i)))
                    rows += len(lp)
                gpu += time.monotonic() - t
                batches += 1
                waiting = []
        took = time.monotonic() - t0
        self.timing = dict(seconds=round(took, 1), per_minute=round(60 * len(games) / took), gpu=round(gpu, 1), waiting=round(idle, 1),
                           batches=batches, rows=rows)
        return [done[g["id"]] for g in games]
