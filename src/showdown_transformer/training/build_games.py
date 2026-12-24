"""Check every downloaded game and pack the good ones for fast random reading.

    python -m showdown_transformer.training.build_games OUT SOURCE...      (parquet files or .jsonl files; several sources are deduplicated together)

OUT gets games.bin (each log compressed on its own), index.npz (where each game is, ratings, year, split) and
report.json (how many games each rule dropped, by year). Rerunning replaces them only once everything has finished.
"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import time
import zlib

import numpy as np

MIN_TURNS, HELD_OUT = 5, 100            # one game in 100 is held out
DROP = {"c", "c:", "j", "l", "n", "J", "L", "N", "t:", "raw", "html", "uhtml", "inactive", "inactiveoff", "chat", "", "player",
        "badge", "message", "-message", "debug", "bigerror", "error", "rated", "teamsize", "gametype", "rule", "gen", "tier"}


def clean_id(text):
    return "".join(c for c in (text or "").lower() if c.isascii() and c.isalnum())


def check(rid, formatid, log):
    """(reason to drop or None, facts)."""
    base = rid.removeprefix("smogtours-")
    if formatid != "gen9ou" or not base.startswith("gen9ou-"):
        return "other_format", None
    names, rated, poke, turns, faints, result, body, started = {}, [0, 0], [0, 0], 0, [0, 0], None, [], False
    for ln in log.splitlines():
        p = ln.split("|", 5)
        if len(p) < 2 or p[0]:
            continue
        k = p[1]
        if k == "player" and len(p) > 3 and p[2] in ("p1", "p2") and p[3] and not started:
            s = int(p[2][1]) - 1
            names[s] = clean_id(p[3]) or p[3]
            r = p[5].split("|")[0] if len(p) > 5 else ""
            rated[s] = int(r) if r.isdigit() else rated[s]
        elif k == "poke" and p[2] in ("p1", "p2"):
            poke[int(p[2][1]) - 1] += 1
        elif k == "start":
            started = True
        elif k == "turn":
            turns += 1
        elif k == "faint" and p[2][:2] in ("p1", "p2"):
            faints[int(p[2][1]) - 1] += 1
        elif k == "win":
            result = clean_id(p[2]) or p[2]
            break
        elif k == "tie":
            result = "tie"
            break
        if started and k not in DROP:
            body.append(ln)
    if len(names) != 2 or names[0] == names[1] or not started:
        return "players", None
    if poke != [6, 6]:
        return "not_six", None
    if result is None:
        return "no_result", None
    if result != "tie" and result not in names.values():
        return "winner_unknown", None
    if turns < MIN_TURNS:
        return "too_short", None
    won = -1 if result == "tie" else [s for s in (0, 1) if names[s] == result][0]
    if won >= 0 and faints[won] >= 6 and faints[1 - won] < 6 and "Revival Blessing" not in log:
        return "winner_wrong", None
    return None, (rated, turns, won, hashlib.blake2b("\n".join(body).encode(), digest_size=8).digest())


def rows(source, part):
    if source.suffix == ".jsonl":
        with source.open() as f:
            for i, line in enumerate(f):
                if i % part[1] == part[0]:
                    r = json.loads(line)
                    yield r["id"], r.get("format", "gen9ou"), r["uploadtime"], r["log"]
        return
    import pyarrow.parquet as pq
    f = pq.ParquetFile(source)
    for g in range(f.metadata.num_row_groups):
        kinds = f.read_row_group(g, columns=["formatid"])["formatid"].to_pylist()
        if "gen9ou" not in kinds:
            yield from ((None, k, 0, "") for k in kinds)
            continue
        d = f.read_row_group(g, columns=["id", "formatid", "uploadtime", "log"]).to_pydict()
        yield from zip(d["id"], d["formatid"], d["uploadtime"], d["log"])


def work(job):
    source, part, out = job
    count, facts = Counter(), []
    with out.open("wb") as f:
        for rid, kind, when, log in rows(source, part):
            if rid is None or kind != "gen9ou":
                count["other_format"] += 1
                continue
            year = dt.datetime.fromtimestamp(int(when), dt.timezone.utc).year
            why, x = check(rid, kind, log or "")
            count[f"{year}:{why or 'good'}"] += 1
            if why:
                continue
            blob = zlib.compress(json.dumps([rid, log]).encode(), 6)
            facts.append((rid, f.tell(), len(blob), *x[0], x[1], x[2], x[3], int(when)))
            f.write(blob)
    return out, facts, count


def held_out(rid):
    return int.from_bytes(hashlib.blake2b(rid.encode(), digest_size=8).digest(), "little") % HELD_OUT == 0


def main(out, sources, workers=6):
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for s in sources:
        parts = 4 if s.suffix == ".jsonl" else 1
        jobs += [(s, (i, parts), out / f"part-{len(jobs) + i}.tmp") for i in range(parts)]
    count, ids, bodies, keep = Counter(), set(), set(), []
    at, start = 0, time.time()
    with ProcessPoolExecutor(workers) as pool, (out / "games.tmp").open("wb") as f:
        for n, (path, facts, c) in enumerate(pool.map(work, jobs), 1):
            count += c
            data = path.read_bytes()
            for rid, a, size, r1, r2, turns, won, body, when in facts:
                year = dt.datetime.fromtimestamp(when, dt.timezone.utc).year
                if rid in ids or body in bodies:
                    count[f"{year}:good"] -= 1
                    count[f"{year}:duplicate"] += 1
                    continue
                ids.add(rid)
                bodies.add(body)
                f.write(data[a:a + size])
                keep.append((at, size, r1, r2, turns, won, when, held_out(rid), rid.startswith("smogtours")))
                at += size
            path.unlink()
            print(json.dumps(dict(parts=n, of=len(jobs), kept=len(keep), gb=round(at / 1e9, 2), minutes=round((time.time() - start) / 60, 1))), flush=True)
    names = ("offset", "size", "rating1", "rating2", "turns", "won", "when", "held_out", "tournament")
    kinds = (np.int64, np.int32, np.int16, np.int16, np.int16, np.int8, np.int64, bool, bool)
    cols = {n: np.array(c, k) for n, k, c in zip(names, kinds, zip(*keep))}
    with (out / "index.tmp").open("wb") as f:
        np.savez(f, **cols)
    (out / "games.tmp").replace(out / "games.bin")
    (out / "index.tmp").replace(out / "index.npz")
    (out / "report.json").write_text(json.dumps(dict(sources=[str(s) for s in sources], kept=len(keep), held_out=int(cols["held_out"].sum()),
                                                     counts=dict(sorted(count.items()))), indent=1))
    print("DONE", len(keep), flush=True)


class Games:
    """Random access to the packed games."""

    def __init__(self, folder):
        self.path = Path(folder) / "games.bin"
        self.index = dict(np.load(Path(folder) / "index.npz"))
        self.file = None

    def __len__(self):
        return len(self.index["offset"])

    def __getitem__(self, i):
        if self.file is None:
            self.file = self.path.open("rb")
        self.file.seek(int(self.index["offset"][i]))
        rid, log = json.loads(zlib.decompress(self.file.read(int(self.index["size"][i]))))
        return dict(id=rid, log=log)


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]])
