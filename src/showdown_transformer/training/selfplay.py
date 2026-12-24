"""Self-play (PPO).

    python -m showdown_transformer.training.selfplay train RUN START TEAMS [--main FILE] [--updates N] [--games N]
    python -m showdown_transformer.training.selfplay score CHECKPOINT START TEAMS [--main FILE]

START is the model to begin from, which stays in the opponent mix. TEAMS is a folder of team files in Showdown's export format.
With --main, half of the learner's games use that team, and it gets its own scoring games.
Everything random in update N comes from N, so a resumed run continues as if it had never stopped.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault("PYTHONHASHSEED", "0")
import numpy as np
import torch

from showdown_transformer.training.batching import upload
from showdown_transformer.training.imitate import device_now, power
from showdown_transformer.training.pool import KEYS, Pool
from showdown_transformer import vocabulary
from showdown_transformer.model import hl_gauss_targets
from showdown_transformer.history import VERSION_WHOLE, convert, load_whole

GAMES = 256
SELF, PAST = .6, .2                 # the rest are against the starting model
OURS = .5                           # share of games in which the learner has the main team, if one is given
WARM = 2                            # updates in which only the win prediction learns
RATE, NEW_RATE = 2e-5, 1e-4         # old layers, new lookups
BATCH, PASSES, CLIP, DECAY = 256, 2, .2, .95
TARGET_KL, ENTROPY, VALUE, VALUE_PULL = .01, .004, .5, .25
TOP, REST = .35, .25                # learn from the most surprising 35% of decisions, and a reweighted quarter of the others
AVERAGE = .98                       # the scored model is a running average of the weights
SNAP, KEEP, SAVE, CHECK = 20, 20, 5, 50
WORKERS, WIDTH = 6, 32
GOAL = 1_000_000


def write(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def checkpoint(model, **more):
    return dict(feature_version=VERSION_WHOLE, vocabulary=vocabulary.DIGEST, config=vars(model.config).copy(), model=model.state_dict(), **more)


def load_start(path, device):
    """Any whole-battle or version 3 checkpoint."""
    version = torch.load(path, map_location="cpu", weights_only=True)["feature_version"]
    return convert(path, device) if version == 3 else load_whole(path, device)[0]


def teams(folder, main_team=None):
    """The main team, if any, and all teams grouped by roster."""
    pool = {}
    for f in sorted(p for p in Path(folder).iterdir() if p.suffix in (".txt", ".gen9ou_team")):
        text = f.read_text().strip() + "\n"
        species = [block.splitlines()[0].split(" @ ")[0].strip() for block in text.split("\n\n") if block.strip()]
        pool.setdefault("|".join(sorted(species)), []).append(text)
    if not pool:
        raise ValueError(f"No team files in {folder}")
    return Path(main_team).read_text().strip() + "\n" if main_team else None, pool


def schedule(step, n, ours, pool, past):
    rng, names, out = random.Random(1_000_003 * step + 7), sorted(pool), []
    for i in range(n):
        kind = "self" if i < round(SELF * n) else "past" if past and i < round((SELF + PAST) * n) else "base"
        mine = ours if ours and rng.random() < OURS else rng.choice(pool[rng.choice(names)])
        pair, nets, record = [mine, rng.choice(pool[rng.choice(names)])], ["new", "new" if kind == "self" else kind], [True, kind == "self"]
        if rng.random() < .5:
            pair, nets, record = pair[::-1], nets[::-1], record[::-1]
        out.append(dict(id=i, kind=kind, ours=mine is ours, teams=pair, nets=nets, record=record, greedy=(False, False),
                        seed=[rng.randrange(1, 65536) for _ in range(4)]))
    return out


def advantages(value, outcome):
    """How much better each choice turned out than expected. Outcome and values run from -1 (loss) to 1."""
    out, run, after = np.empty_like(value), 0., outcome
    for t in range(len(value) - 1, -1, -1):
        run = after - value[t] + DECAY * run
        out[t], after = run, value[t]
    return out


def gather(games):
    """All recorded decisions of finished games as one table."""
    parts, at = [], 0
    for g in games:
        for s, seat in enumerate(g["seats"]):
            if seat is None or g["score"] is None:
                continue
            outcome = 2 * (g["score"] if s == 0 else 1 - g["score"]) - 1
            adv = advantages(seat["value"], outcome)
            parts.append(dict(seat["obs"], turns_cat=seat["cat"], turns_num=seat["num"], turn_count=seat["count"], turn_start=np.full(len(adv), at),
                              action=seat["action"], logp=seat["logp"], adv=adv, goal=np.full(len(adv), outcome, np.float32), value=seat["value"]))
            at += len(seat["cat"])
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def choose(adv, rng):
    """Which decisions to learn from, and the weights that keep the average unbiased."""
    size = np.abs(adv)
    top = size >= np.quantile(size, 1 - TOP)
    rest = ~top & (rng.random(len(adv)) < REST)
    return np.flatnonzero(top | rest), np.where(top, 1., 1 / REST).astype(np.float32)


def learn(net, opt, table, step, scale, device):
    rng, warm = np.random.default_rng(step), step <= WARM
    adv = (table["adv"] - table["adv"].mean()) / (table["adv"].std() + 1e-6)
    rows, weight = choose(adv, rng)
    if warm:
        rows, weight = np.arange(len(adv)), np.ones(len(adv), np.float32)
    turns = {k: table[k] for k in ("turns_cat", "turns_num")}
    per_row = [k for k in KEYS + ("turn_count", "turn_start", "action", "logp", "goal")]
    data = upload({**{k: table[k] for k in per_row}, **turns, "adv": adv.astype(np.float32), "weight": weight}, device)
    count, seen, kl = table["turn_count"], [], 0.
    for group in opt.param_groups:
        group["lr"] = group["base"] * scale
    for go in range(1 if warm else PASSES):
        order, inside = rng.permutation(rows), []
        for a in range(0, len(order) - BATCH // 2, BATCH):
            pick = order[a:a + BATCH]
            ix = torch.as_tensor(pick, device=device)
            b = {k: v if k in turns else v[ix] for k, v in data.items()}
            logits, value = net.heads(dict(b, turn_longest=int(count[pick].max())), 0. if warm else VALUE_PULL)
            w = b["weight"] / b["weight"].sum()
            logp = logits.log_softmax(-1)
            chosen = logp.gather(1, b["action"].long()[:, None])[:, 0]
            shift = chosen - b["logp"]
            ratio = shift.exp()
            gain = torch.minimum(ratio * b["adv"], ratio.clamp(1 - CLIP, 1 + CLIP) * b["adv"])
            entropy = -(logp.exp() * logp.masked_fill(~b["mask"].bool(), 0)).sum(-1)
            fit = -((hl_gauss_targets(b["goal"], net.config.value_bins, net.config.value_sigma) * value.log_softmax(-1)).sum(-1) * w).sum()
            loss = VALUE * fit if warm else -(gain * w).sum() - ENTROPY * (entropy * w).sum() + VALUE * fit
            opt.zero_grad(set_to_none=True)
            loss.backward()
            size = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
            inside.append(torch.stack([((ratio - 1 - shift) * w).sum(), ((ratio - 1).abs() > CLIP).float().mean(), (entropy * w).sum(), fit, size]).detach())
        inside = torch.stack(inside).cpu().numpy()
        if not np.isfinite(inside).all():
            raise FloatingPointError("Learning produced a number that is not finite")
        seen.append(inside)
        kl = float(inside[len(inside) // 2:, 0].mean())
        if kl > 1.5 * TARGET_KL:
            break
    if not warm:
        scale = float(np.clip(scale * (1.25 if kl < TARGET_KL / 2 else .7 if kl > 1.5 * TARGET_KL else 1.), .1, 8.))
    m = np.concatenate(seen).mean(0)
    spread = 1 - np.var(table["goal"] - table["value"]) / max(np.var(table["goal"]), 1e-6)
    return scale, dict(kl=round(kl, 5), clipped=round(float(m[1]), 3), entropy=round(float(m[2]), 3), value_loss=round(float(m[3]), 3),
                       gradient=round(float(m[4]), 2), explained=round(float(spread), 3), decisions=len(adv), used=len(rows), passes=len(seen))


# ------------------------------------------------------------------------------------------------------------ scoring

def panel(ours, pool, games=400):
    """Fixed scoring games as (roster, seat of our side, teams, seed), each played from both seats."""
    rng, names, out = random.Random(1515), sorted(pool), {}
    for kind in ("team", "mixed") if ours else ("mixed",):
        rows = []
        for i in range(games):
            foe = names[i % len(names)]
            mine = ours if kind == "team" else rng.choice(pool[rng.choice(names)])
            rows.append((foe, [mine, rng.choice(pool[foe])], [rng.randrange(1, 65536) for _ in range(4)]))
        out[kind] = [(n, s, t[::1 - 2 * s], seed) for n, t, seed in rows for s in (0, 1)]
    return out


def score(pool, net, base, rows):
    got = pool.run({"new": net, "base": base}, [dict(id=i, teams=t, seed=seed, nets=["new", "base"][::1 - 2 * s], greedy=(True, True), record=(False, False))
                                                for i, (_, s, t, seed) in enumerate(rows)])
    return [None if g["score"] is None else g["score"] if s == 0 else 1 - g["score"] for g, (_, s, _, _) in zip(got, rows)]


def compare(rows, new, old):
    """Score, and the paired gain over the starting model with its 95% interval, resampling whole rosters."""
    groups = {}
    for (roster, *_), a, b in zip(rows, new, old):
        if a is not None and b is not None:
            groups.setdefault(roster, []).append((a, b))
    x = np.array([(sum(a for a, _ in g), sum(b for _, b in g), len(g)) for g in groups.values()], float)
    draws = x[np.random.default_rng(0).integers(0, len(x), (4000, len(x)))].sum(1)
    low, high = np.quantile((draws[:, 0] - draws[:, 1]) / draws[:, 2], (.025, .975))
    a, b, n = x.sum(0)
    return dict(score=round(100 * a / n, 1), start=round(100 * b / n, 1), gain=round(100 * (a - b) / n, 1), low=round(100 * low, 1), high=round(100 * high, 1), games=int(n))


# ----------------------------------------------------------------------------------------------------------- training

def train(root, start_from, folder, main_team, updates, games):
    root.mkdir(parents=True, exist_ok=True)
    (root / "past").mkdir(exist_ok=True)
    lock = (root / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit("This run is already training.")
    device = device_now()
    torch.manual_seed(15)
    base = load_start(start_from, device).eval().requires_grad_(False)
    net, mean, older = (copy.deepcopy(base) for _ in range(3))
    net.requires_grad_(True)
    fresh = [p for k, p in net.named_parameters() if k.startswith(("turn_in.", "nothing", "lookups."))]
    known = {id(p) for p in fresh}
    opt = torch.optim.AdamW([dict(params=[p for p in net.parameters() if id(p) not in known], base=RATE), dict(params=fresh, base=NEW_RATE)],
                            lr=RATE, eps=1e-5, weight_decay=0.)
    step, played, scale = 0, 0, 1.
    if (root / "latest.pt").exists():
        saved = torch.load(root / "latest.pt", map_location=device, weights_only=True)
        net.load_state_dict(saved["model"])
        mean.load_state_dict(saved["mean"])
        opt.load_state_dict(saved["optimizer"])
        step, played, scale = saved["step"], saved["games"], saved["scale"]
        print("resumed at update", step, flush=True)
    ours, pool_teams = teams(folder, main_team)
    panels = panel(ours, pool_teams)

    def save():
        write(root / "latest.pt", checkpoint(net, mean=mean.state_dict(), optimizer=opt.state_dict(), step=step, games=played, scale=scale))

    def log(name, row):
        with (root / name).open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    def paused():
        return (root / "STOP").exists() or (power() or 100) <= 20

    with Pool(device, WORKERS, WIDTH) as pool:
        start = root / "start-scores.json"
        if not start.exists() and CHECK <= updates:
            start.write_text(json.dumps({k: score(pool, base, base, rows) for k, rows in panels.items()}))
        while step < updates and played < GOAL and not paused():
            t, now = time.monotonic(), step + 1
            past = sorted((int(p.stem) for p in (root / "past").glob("*.pt") if int(p.stem) < now))[-KEEP:]
            if past:
                older.load_state_dict(load_whole(root / f"past/{random.Random(now).choice(past)}.pt", device)[0].state_dict())
            plan = schedule(now, games, ours, pool_teams, past)
            net.eval()                              # no dropout anywhere, so playing and learning see the same network
            got = pool.run({"new": net, "past": older, "base": base}, plan)
            playing = time.monotonic() - t
            table = gather(got)
            scale, row = learn(net, opt, table, now, scale, device)
            with torch.no_grad():
                keep = min(AVERAGE, now / (now + 5))
                for a, b in zip(mean.parameters(), net.parameters()):
                    a.lerp_(b, 1 - keep)
            step, played = now, played + len(got)
            wins = {}
            for g, r in zip(plan, got):
                if g["kind"] != "self" and r["score"] is not None:
                    mine = g["nets"].index("new")
                    wins.setdefault(g["kind"] + (" ours" if g["ours"] else " mixed"), []).append(r["score"] if mine == 0 else 1 - r["score"])
            log("metrics.jsonl", dict(step=step, games=played, **row, scale=round(scale, 3), unfinished=sum(r["score"] is None for r in got),
                                      wins={k: [round(sum(v), 1), len(v)] for k, v in wins.items()}, play_s=round(playing, 1),
                                      learn_s=round(time.monotonic() - t - playing, 1), time=time.strftime("%d %H:%M")))
            if step % SNAP == 0:
                write(root / f"past/{step}.pt", checkpoint(net))
                for p in sorted((root / "past").glob("*.pt"), key=lambda p: int(p.stem))[:-KEEP - 5]:
                    p.unlink()
            if step % CHECK == 0:
                before = json.loads(start.read_text())
                new = {k: score(pool, mean, base, panels[k]) for k in before}
                log("checks.jsonl", dict(check=step, games=played, **{k: compare(panels[k], new[k], before[k]) for k in before}))
                write(root / f"step-{step}.pt", checkpoint(mean, step=step, games=played))
            if step % SAVE == 0 or step == updates or paused():
                save()
    print("paused" if step < updates and played < GOAL else "finished", "at update", step, flush=True)
    return 0 if step >= updates or played >= GOAL or (root / "STOP").exists() else 3


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=("train", "score"))
    a.add_argument("path", type=Path)
    a.add_argument("start", type=Path)
    a.add_argument("teams", type=Path)
    a.add_argument("--main", type=Path)
    a.add_argument("--updates", type=int, default=100_000)
    a.add_argument("--games", type=int, default=GAMES)
    a = a.parse_args()
    torch.set_num_threads(2)
    if a.what == "train":
        sys.exit(train(a.path, a.start, a.teams, a.main, a.updates, a.games))
    device = device_now()
    base = load_start(a.start, device).eval().requires_grad_(False)
    net = load_whole(a.path, device)[0].eval().requires_grad_(False)
    with Pool(device, WORKERS, WIDTH) as pool:
        for name, rows in panel(*teams(a.teams, a.main)).items():
            print(name, json.dumps(compare(rows, score(pool, net, base, rows), score(pool, base, base, rows))))


if __name__ == "__main__":
    main()
