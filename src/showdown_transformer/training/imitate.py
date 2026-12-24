"""Teach the policy from human games.

    python -m showdown_transformer.training.imitate train RUN GAMES [--total N] [--batch N]     GAMES is a folder made by build_games
    python -m showdown_transformer.training.imitate check RUN GAMES                             score the current model on held-out games

Games come in one fixed order: recent strong games first, shuffled, then everything else, shuffled. A checkpoint
remembers its place, so a paused run continues with the very next batch, on this Mac or on a rented machine.
To pause: create the file STOP inside RUN.
When more games stop paying off (see `flat`), it lowers the learning rate over the last stretch and finishes.
"""
import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import copy
import fcntl
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import torch
from torch.nn import functional as F

from showdown_transformer.training.build_games import Games
from showdown_transformer.training.batching import upload
from showdown_transformer.training.pool import KEYS

RATE, WARM, DECAY, CLIP = 3e-4, 1000, .01, 1.
VALUE, FOE = .5, .15
BLOCK, CHUNK = 3072, 32                 # games shuffled together, and games per worker job
JUDGE = 8                               # learn the winner from one decision in this many. All decisions of a game share one answer,
                                        # and learning from every one taught the model to recognise games instead of judging positions
LAST = 250                              # a few endless games would otherwise fill whole batches; self-play stops here too
NEAR = 64                               # turns every row makes room for; longer battles are handled separately
SAVE_S, CHECK_S, CHECK_SEEN = 600, 1800, 2_500_000
# Enough is enough: over the last SPAN decisions the held-out move error fell by less than GAIN, twice in a row.
FLOOR, SPAN, GAIN = 20_000_000, 10_000_000, .005
COOL = .15                              # the closing stretch, as a share of what has been seen
AVERAGE = .999


# ----------------------------------------------------------------------------------------------------------- the data

_games = None


def _leave_with(parent):
    """A killed trainer cannot tidy up, so its workers watch for that themselves."""
    while os.getppid() == parent:
        time.sleep(5)
    os._exit(0)


def _open(folder):
    global _games
    threading.Thread(target=_leave_with, args=(os.getppid(),), daemon=True).start()
    _games = Games(folder)


def _decode(picks):
    from showdown_transformer.training.replay_stream import decode
    count, seats = Counter(), []
    for i in picks:
        try:
            seats += decode(_games[i], count)
        except Exception as e:                      # one broken game must not stop a night of training
            count[f"game_{type(e).__name__}"] += 1
    return merge(seats), count


def merge(seats):
    """Join seats into flat arrays. `seat` says whose turn records a decision uses, `first` where those begin."""
    if not seats:
        return None
    n = [len(s["action"]) for s in seats]
    turns = [len(s["cat"]) for s in seats]
    out = {k: np.concatenate([s["obs"][k] for s in seats]) for k in KEYS}
    out.update({k: np.concatenate([s[k] for s in seats]) for k in ("count", "action", "weight", "sure", "foe", "forced", "cat", "num")})
    out.update(seat=np.repeat(np.arange(len(seats)), n), first=np.concatenate(([0], np.cumsum(turns)[:-1])).astype(np.int64),
               outcome=np.repeat([s["outcome"] for s in seats], n).astype(np.float32), rating=np.repeat([s["rating"] for s in seats], n))
    return out


def join(parts):
    parts = [p for p in parts if p]
    seats, turns = 0, 0
    for p in parts:
        p["seat"] = p["seat"] + seats
        p["first"] = p["first"] + turns
        seats, turns = seats + len(p["first"]), turns + len(p["cat"])
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def order(index):
    top, year = np.maximum(index["rating1"], index["rating2"]), index["when"] >= 1735689600      # 2025 onwards
    usable = ~index["held_out"]
    first = usable & year & (top >= 1600)
    rng = np.random.default_rng(50)
    return np.concatenate((rng.permutation(np.flatnonzero(first)), rng.permutation(np.flatnonzero(usable & ~first)))), int(first.sum())


def held_out(index):
    """A fixed set of games never trained on, half of them with a player at 1800 or more."""
    top = np.maximum(index["rating1"], index["rating2"])
    usable = index["held_out"] & (index["when"] >= 1735689600)
    rng = np.random.default_rng(51)
    strong, rest = np.flatnonzero(usable & (top >= 1800)), np.flatnonzero(usable & (top < 1800) & (top >= 1300))
    return np.concatenate((rng.permutation(strong)[:200], rng.permutation(rest)[:200]))


class Loader:
    """Decodes one block ahead in worker processes."""

    def __init__(self, folder, workers):
        self.games = Games(folder)
        self.order, self.strong = order(self.games.index)
        self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_open, initargs=(str(folder),))
        self.jobs, self.count = {}, Counter()
        self.blocks = max(1, len(self.order) // BLOCK)      # a small set of games still makes one block
        self.ahead = max(1, math.ceil(2 * workers * CHUNK / BLOCK))      # one on the Mac, more with many workers

    def ask(self, picks):
        return [self.pool.submit(_decode, picks[i:i + CHUNK]) for i in range(0, len(picks), CHUNK)]

    def collect(self, jobs):
        got = [j.result() for j in jobs]
        for _, c in got:
            self.count += c
        return join([g for g, _ in got])

    def block(self, b):
        for k in range(b, b + 1 + self.ahead):
            if k not in self.jobs and k < self.blocks:
                self.jobs[k] = self.ask(self.order[k * BLOCK:(k + 1) * BLOCK])
        return self.collect(self.jobs.pop(b))

    def close(self):
        self.pool.shutdown(cancel_futures=True)


def pick(table, rows, device):
    """One batch. Only the turns these decisions can look back at are sent."""
    seats, where = np.unique(table["seat"][rows], return_inverse=True)
    count = table["count"][rows].astype(np.int64)
    need = np.zeros(len(seats), np.int64)
    np.maximum.at(need, where, count)
    begin = np.concatenate(([0], np.cumsum(need)[:-1]))
    take = np.concatenate([np.arange(f, f + n) for f, n in zip(table["first"][seats], need)] or [np.zeros(0, int)]).astype(np.int64)
    # Rounded up to a few sizes. The Mac keeps GPU memory for every size it meets, which grew to 25 GB. Nobody looks at the extra rows.
    spare = -len(take) % 2048
    sent = {k: table[k][rows] for k in KEYS}
    sent.update(turns_cat=np.pad(table["cat"][take], ((0, spare), (0, 0))), turns_num=np.pad(table["num"][take], ((0, spare), (0, 0))), turn_start=begin[where], turn_count=count,
                action=table["action"][rows], outcome=table["outcome"][rows], weight=table["weight"][rows], foe=table["foe"][rows])
    if "judge" in table:
        sent["judge"] = table["judge"][rows]
    got = upload(sent, device)
    got.update(turn_longest=-(-int(count.max()) // 32) * 32, turn_near=NEAR, turn_far=torch.as_tensor(np.flatnonzero(count > NEAR), device=device))
    return got


# ------------------------------------------------------------------------------------------------------- the learning

def foe_losses(aux, b, names):
    """Cross-entropy of the opponent's next action, only where the log shows it."""
    known = torch.cat((torch.ones_like(b["present"][:, :1], dtype=torch.bool), b["present"][:, 8:13].bool()), -1)
    target, move, tera = b["foe"].unbind(-1)
    ok = (target >= 0) & known.gather(1, target.clamp(0, 5)[:, None])[:, 0]
    logits = aux["opp_switch_logits"].float().masked_fill(~known, -1e9)
    each = F.cross_entropy(logits, target.clamp(0, 5), reduction="none")
    switch = torch.where(ok, each, 0.).sum() / ok.sum().clamp(min=1)
    ok2 = move > 0
    scores = aux["opp_move_query"].float() @ names.float().T / math.sqrt(names.shape[1])
    said = torch.where(ok2, F.cross_entropy(scores, move, reduction="none"), 0.).sum() / ok2.sum().clamp(min=1)
    ok3 = tera >= 0
    used = torch.where(ok3, F.binary_cross_entropy_with_logits(aux["opp_tera_logit"].float(), tera.clamp(min=0).float(), reduction="none"), 0.)
    return switch + said + used.sum() / ok3.sum().clamp(min=1)


def hl_gauss_each(value, outcome, config):
    """The model's own value loss, but one number per decision."""
    from showdown_transformer.model import hl_gauss_targets
    return -(hl_gauss_targets(outcome, config.value_bins, config.value_sigma) * value.log_softmax(-1)).sum(-1)


def losses(net, b, device):
    with torch.autocast(device.type, torch.bfloat16):
        logits, value, aux = net.outputs(b)
    each = F.cross_entropy(logits.float(), b["action"], reduction="none")
    policy = (each * b["weight"]).sum() / b["weight"].sum()
    if "judge" in b:
        v = (hl_gauss_each(value.float(), b["outcome"], net.config) * b["judge"]).sum() / b["judge"].sum().clamp(min=1)
    else:
        v = net.value_loss(value.float(), b["outcome"])
    foe = foe_losses(aux, b, net.names.weight)
    return policy + VALUE * v + FOE * foe, policy, v, foe


@torch.no_grad()
def examine(net, table, device, batch=1024):
    """Agreement with the players and winner prediction, split by the player's rating."""
    right, nll, sign, odds = [], [], [], []
    for at in range(0, len(table["action"]), batch):
        rows = np.arange(at, min(at + batch, len(table["action"])))
        b = pick(table, rows, device)
        with torch.autocast(device.type, torch.bfloat16):
            if hasattr(net, "outputs"):
                logits, value, aux = net.outputs(b)
            else:
                logits, value = net.heads(b)
        right.append((logits.argmax(-1) == b["action"]).cpu().numpy())
        nll.append(F.cross_entropy(logits.float(), b["action"], reduction="none").cpu().numpy())
        said = net.value_scalar(value.float())
        sign.append((said.sign() == b["outcome"]).cpu().numpy())
        odds.append(F.binary_cross_entropy(((said + 1) / 2).clamp(.001, .999), (b["outcome"] + 1) / 2, reduction="none").cpu().numpy())
    right, nll, sign, odds = map(np.concatenate, (right, nll, sign, odds))
    r, a, free = table["rating"], table["action"], ~table["forced"]
    out = {}
    for name, m in (("1800+", r >= 1800), ("1600-1799", (r >= 1600) & (r < 1800)), ("under 1600", r < 1600), ("all", r >= 0),
                    ("switches", free & (a >= 4) & (a < 9)), ("moves", a < 4), ("menu fully seen", table["sure"] == 1.)):
        if m.any():
            out[name] = dict(n=int(m.sum()), agree=round(100 * float(right[m].mean()), 2), nll=round(float(nll[m].mean()), 4), winner=round(100 * float(sign[m].mean()), 2), odds=round(float(odds[m].mean()), 4))      # odds: .693 is a coin flip
    return out


# ------------------------------------------------------------------------------------------------------------ the run

def power():
    if platform.system() != "Darwin":
        return None
    text = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    found = re.search(r"(\d+)%", text)
    return int(found[1]) if "Battery Power" in text and found else None


def write(path, data):
    tmp = path.with_suffix(".tmp")
    if isinstance(data, str):
        tmp.write_text(data)
    else:
        torch.save(data, tmp)
    tmp.replace(path)


def rate(step, seen, total):
    return RATE * min(1., (step + 1) / WARM) * (.05 + .95 * .5 * (1 + math.cos(math.pi * min(1., seen / total))))


def flat(checks):
    """True when the last two checks both show that SPAN more decisions bought less than GAIN."""
    def gain(row):
        before = [c for c in checks if c["seen"] <= row["seen"] - SPAN]
        return before[-1]["all"]["nll"] - row["all"]["nll"] if before else math.inf
    return len(checks) >= 2 and checks[-2]["seen"] >= FLOOR and all(gain(c) < GAIN for c in checks[-2:])


def cooling(cool, seen):
    """The closing stretch: from the rate it had down to a twentieth of it."""
    done = min(1., (seen - cool["from"]) / (cool["to"] - cool["from"]))
    return cool["rate"] * (.05 + .95 * .5 * (1 + math.cos(math.pi * done)))


def device_now():
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def groups(net):
    decay = [p for n, p in net.named_parameters() if p.ndim >= 2 and not n.startswith(("names", "roles")) and "age" not in n]
    known = {id(p) for p in decay}
    return [dict(params=decay, weight_decay=DECAY), dict(params=[p for p in net.parameters() if id(p) not in known], weight_decay=0.)]


def train(root, folder, total, batch, workers, limit=None, until=None, baseline=None):
    from showdown_transformer.policy import BigPolicy, pack_model
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("This run is already training.")
    shutil.copytree(Path(__file__).parents[1], root / "code", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.so"))     # what this run was trained with
    device = device_now()
    torch.manual_seed(50)
    net = BigPolicy().to(device)
    mean = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.AdamW(groups(net), lr=RATE, betas=(.9, .98), eps=1e-6)
    step = seen = block = at = 0
    cool = None
    if (root / "latest.pt").exists():
        saved = torch.load(root / "latest.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(saved["model"])
        mean.load_state_dict(saved["mean"])
        opt.load_state_dict(saved["optimizer"])
        step, seen, block, at = (saved[k] for k in ("step", "seen", "block", "at"))
        cool = saved.get("cool")
        total = cool["to"] if cool else total
        if saved["batch"] != batch:
            at = -(-at * saved["batch"] // batch)       # another batch size: move on to the next unseen rows
        if saved.get("games_in_block", 768) != BLOCK:   # blocks were smaller: go on from the next whole one, a few games are skipped
            block, at = math.ceil((block + (at > 0)) * saved.get("games_in_block", 768) / BLOCK), 0
        print("resumed at step", step, "block", block, flush=True)

    def log(name, row):
        with (root / name).open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def status(state, **more):
        write(root / "status.json", json.dumps(dict(state=state, pid=os.getpid(), when=time.time(), step=step, seen=seen, total=total, **more)))

    def save():
        write(root / "latest.pt", pack_model(net, mean={k: v.cpu() for k, v in mean.state_dict().items()}, optimizer=opt.state_dict(),
                                             step=step, seen=seen, block=block, at=at, batch=batch, cool=cool, games_in_block=BLOCK))

    loader = Loader(folder, workers)
    status("starting")
    test = loader.collect(loader.ask(held_out(loader.games.index)))
    if baseline and not (root / "baseline.json").exists():
        from showdown_transformer.history import convert
        write(root / "baseline.json", json.dumps(examine(convert(baseline, device).eval().requires_grad_(False), test, device)))

    def check():
        row = dict(step=step, seen=seen, when=time.time(), time=time.strftime("%d %H:%M"), **examine(mean, test, device))
        log("checks.jsonl", row)
        write(root / f"model-{step}.pt", pack_model(mean, step=step, seen=seen))
        for p in sorted(root.glob("model-*.pt"), key=lambda p: int(p.stem.split("-")[1]))[:-4]:
            p.unlink()

    def finish(reason):
        """Start the closing stretch, or leave it alone if it has begun or the end is near anyway."""
        nonlocal cool, total
        end = seen + int(COOL * seen)
        if cool is None and end < total:
            cool, total = {"from": seen, "to": end, "rate": rate(step, seen, total), "why": reason}, end
            print("closing stretch:", json.dumps(cool), flush=True)

    params = [p for p in net.parameters()]
    recent, saved_at, checked_at, checked_seen, why = deque(maxlen=40), time.monotonic(), time.monotonic(), seen, None
    recent.append((time.monotonic(), seen))
    sums, n = torch.zeros(4, device=device), 0
    try:
        while block < loader.blocks and seen < total and not why:
            table = loader.block(block)
            rows = np.random.default_rng((50, block)).permutation(np.flatnonzero(table["count"] <= LAST))
            table["judge"] = (np.random.default_rng((51, block)).random(len(table["count"])) < 1 / JUDGE).astype(np.float32)
            for k in range(at, len(rows) // batch):
                b = pick(table, np.sort(rows[k * batch:(k + 1) * batch]), device)
                for g in opt.param_groups:
                    g["lr"] = cooling(cool, seen) if cool else rate(step, seen, total)
                loss, *parts = losses(net, b, device)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(params, CLIP)
                opt.step()
                step, seen, at, n = step + 1, seen + batch, k + 1, n + 1
                with torch.no_grad():
                    keep = min(AVERAGE, step / (step + 10))
                    torch._foreach_lerp_(list(mean.parameters()), params, 1 - keep)
                    sums += torch.stack([p.detach() for p in parts] + [norm.detach()])
                loss.item()                         # wait here: queued-up steps can choke the Mac's GPU
                if step % 50 == 0:
                    policy, value, foe, size = (sums / n).tolist()
                    sums, n = torch.zeros(4, device=device), 0
                    if not math.isfinite(policy + value + foe + size):
                        raise FloatingPointError("The loss stopped being a number. The last save is good.")
                    recent.append((time.monotonic(), seen))
                    speed = (recent[-1][1] - recent[0][1]) / max(1e-6, recent[-1][0] - recent[0][0])
                    log("metrics.jsonl", dict(step=step, seen=seen, block=block, policy=round(policy, 4), value=round(value, 4), foe=round(foe, 4), grad=round(size, 2),
                                              lr=round(opt.param_groups[0]["lr"], 7), per_s=round(speed), gb=round(torch.mps.driver_allocated_memory() / 1e9, 1) if device.type == "mps" else None, time=time.strftime("%d %H:%M:%S")))
                    status("running", per_s=speed, strong_games=loader.strong, games=(block + k * batch / len(rows)) * BLOCK, all_games=len(loader.order), dropped=dict(loader.count))
                    why = "battery at 20%" if (power() or 100) <= 20 else "limit" if limit and step >= limit else "out of time" if until and time.time() >= until else None
                now = time.monotonic()
                if step % 10 == 0 and (root / "STOP").exists():
                    why = "stop file"
                if step % 100 == 0 and device.type == "mps":
                    torch.mps.empty_cache()
                if why or now - saved_at > SAVE_S:
                    save()
                    saved_at = now
                if not why and (now - checked_at > CHECK_S or seen - checked_seen >= CHECK_SEEN):
                    check()
                    if flat([json.loads(x) for x in (root / "checks.jsonl").open()]):
                        finish("flat")
                    checked_at, checked_seen = time.monotonic(), seen
                    recent.clear()
                    recent.append((checked_at, seen))
                if why or seen >= total:
                    break
            else:
                block, at = block + 1, 0
        if why != "limit":
            check()
        save()
        status("paused" if why else "finished", why=why)
        print("paused:" if why else "finished", why or "", flush=True)
    except BaseException as e:
        status("crashed", why=f"{type(e).__name__}: {e}"[:300])
        raise
    finally:
        loader.close()
    return 3 if why == "battery at 20%" else 0


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("train", "check"))
    a.add_argument("run", type=Path)
    a.add_argument("games", type=Path)
    a.add_argument("--total", type=int, default=100_000_000, help="decisions the learning-rate schedule is planned for")
    a.add_argument("--batch", type=int, default=512)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--until", type=float, help="clock time (seconds since 1970) to save and stop at, for a rented machine")
    a.add_argument("--limit", type=int, help="stop after this step (for tests)")
    a.add_argument("--baseline", type=Path, help="an earlier version 3 checkpoint to score once for comparison")
    a = a.parse_args()
    if a.what == "train":
        sys.exit(train(a.run, a.games, a.total, a.batch, a.workers, a.limit, a.until, a.baseline))
    from showdown_transformer.policy import load_big
    device = device_now()
    loader = Loader(a.games, a.workers)
    test = loader.collect(loader.ask(held_out(loader.games.index)))
    print(json.dumps(examine(load_big(a.run / "latest.pt", device, "mean")[0].eval(), test, device), indent=1))
    loader.close()


if __name__ == "__main__":
    main()
