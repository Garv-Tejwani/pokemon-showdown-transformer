"""Exact side conditions, hazard layers, durations and volatile effects, read from raw battle log lines."""

import argparse
import re
import sqlite3
import struct
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


# Exact 24 competitive volatiles tracked as a multi-hot bitmask (matches live poke-env & poke-engine).
V3_VOLATILES = (
    "substitute",
    "encore",
    "taunt",
    "torment",
    "leechseed",
    "confusion",
    "curse",
    "yawn",
    "perish",
    "protosynthesis",
    "quarkdrive",
    "saltcure",
    "focusenergy",
    "roost",
    "partiallytrapped",
    "disable",
    "destinybond",
    "ingrain",
    "aquaring",
    "magnetrise",
    "throatchop",
    "charge",
    "flashfire",
    "glaiverush",
)
VOLATILE_BIT = {name: i for i, name in enumerate(V3_VOLATILES)}

BATON_PASS_MASK = 0
for _bp_name in ("substitute", "leechseed", "ingrain", "aquaring", "focusenergy", "curse", "magnetrise"):
    BATON_PASS_MASK |= 1 << VOLATILE_BIT[_bp_name]

TRAPPING_MOVES = {
    "bind", "clamp", "firespin", "infestation", "magmastorm",
    "sandtomb", "snaptrap", "thundercage", "whirlpool", "wrap", "partiallytrapped",
}

WEATHER_IDS = {
    "none": 0, "noweather": 0,
    "sunnyday": 1, "sun": 1, "desolateland": 1, "harshsun": 1,
    "raindance": 2, "rain": 2, "primordialsea": 2, "heavyrain": 2,
    "sandstorm": 3, "sand": 3,
    "snow": 4, "snowscape": 4, "hail": 4,
}
WEATHER_NAMES = ("noweather", "sunnyday", "raindance", "sandstorm", "snowscape")

TERRAIN_IDS = {
    "none": 0, "nofield": 0,
    "electricterrain": 1,
    "grassyterrain": 2,
    "mistyterrain": 3,
    "psychicterrain": 4,
}
TERRAIN_NAMES = ("nofield", "electricterrain", "grassyterrain", "mistyterrain", "psychicterrain")

# Side-condition + active-counter vector layout (13 uint8 per side):
# [0] stealth_rock (0..1)
# [1] spikes (0..3)
# [2] toxic_spikes (0..2)
# [3] sticky_web (0..1)
# [4] reflect_turns (0..8)
# [5] light_screen_turns (0..8)
# [6] aurora_veil_turns (0..8)
# [7] tailwind_turns (0..4)
# [8] safeguard_turns (0..5)
# [9] wish_turns (0..2: 1 means Wish heals at end of this turn)
# [10] future_sight_turns (0..3: 1 means Future Sight hits this side at end of this turn)
# [11] protect_count (0..3: consecutive Protect-like moves by active mon)
# [12] status_counter (0..8: active mon's Toxic counter or Sleep turns)
SIDE_LEN = 13

PROTECT_MOVES = {
    "protect", "detect", "kingsshield", "spikyshield", "banefulbunker",
    "silktrap", "burningbulwark", "endure", "obstruct", "maxguard",
}

# Field vector layout (6 uint8):
# [0] weather_id (0..4)
# [1] weather_turns (0..8)
# [2] terrain_id (0..4)
# [3] terrain_turns (0..8)
# [4] trick_room_turns (0..5)
# [5] gravity_turns (0..5)
FIELD_LEN = 6

# Packed per-turn binary record: 13B (p1 side) + 13B (p2 side) + 6B (field) + 4B (p1 vol) + 4B (p2 vol) = 40 bytes.
TURN_STRUCT = struct.Struct("<13B13B6BII")


def _clean(text):
    if not text:
        return ""
    if ":" in text:
        prefix, _, rest = text.partition(":")
        if prefix.strip().lower() in ("move", "ability", "item", "effect"):
            text = rest
    return re.sub(r"[^a-z0-9]", "", text.lower())


def normalize_volatile(raw_name, extra_parts=()):
    """Map a Showdown protocol, poke-env, or poke-engine volatile string onto V3_VOLATILES (or None)."""
    for part in extra_parts:
        if "partiallytrapped" in part.lower():
            return "partiallytrapped"
    key = _clean(raw_name)
    if not key:
        return None
    if key in VOLATILE_BIT:
        return key
    if key.startswith("protosynthesis"):
        return "protosynthesis"
    if key.startswith("quarkdrive"):
        return "quarkdrive"
    if key.startswith("perish"):
        return "perish"
    if key in TRAPPING_MOVES:
        return "partiallytrapped"
    return None


def _side_from_target(token):
    if token.startswith("p1"):
        return 0
    if token.startswith("p2"):
        return 1
    return -1


def parse_raw_log(log_text):
    """Parse one raw Pokémon Showdown log into `(p1_name, p2_name, turns_bytes)`.

    `turns_bytes` is a concatenated buffer of `T` packed 32-byte records (`TURN_STRUCT`),
    where record `k` (0-indexed) captures exact side conditions, field conditions, remaining
    turn durations, and active volatile bitmasks at the start of Showdown `|turn|(k+1)|`.
    """
    p1_name = ""
    p2_name = ""
    sides = [[0] * SIDE_LEN, [0] * SIDE_LEN]
    field = [0] * FIELD_LEN
    vols = [0, 0]
    active_status = ["", ""]  # "tox" / "slp" / "" for active p1a / p2a
    turn_chunks = []
    seen_first_turn = False

    for line in log_text.splitlines():
        if not line.startswith("|"):
            continue
        parts = line.split("|")
        if len(parts) < 2:
            continue
        cmd = parts[1]

        if cmd == "player" and len(parts) >= 4:
            if parts[2] == "p1" and not p1_name:
                p1_name = parts[3].strip()
            elif parts[2] == "p2" and not p2_name:
                p2_name = parts[3].strip()

        elif cmd == "turn":
            if seen_first_turn:
                # Decrement timed conditions down to 1 (only explicit -sideend/-weather none/-fieldend zeroes them),
                # matching poke-env's `max(1, length - (turn - started))` parity rule.
                for s in sides:
                    for idx in (4, 5, 6, 7, 8):
                        if s[idx] > 1:
                            s[idx] -= 1
                    # Wish & Future Sight tick down to 0 naturally after firing at end-of-turn.
                    if s[9] > 0:
                        s[9] -= 1
                    if s[10] > 0:
                        s[10] -= 1
                if field[1] > 1:
                    field[1] -= 1
                if field[3] > 1:
                    field[3] -= 1
                if field[4] > 1:
                    field[4] -= 1
                if field[5] > 1:
                    field[5] -= 1
            seen_first_turn = True
            turn_chunks.append(TURN_STRUCT.pack(*sides[0], *sides[1], *field, vols[0], vols[1]))

        elif cmd == "move" and len(parts) >= 4:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0:
                mv = _clean(parts[3])
                failed = any("[fail]" in p.lower() or "[still]" in p.lower() for p in parts[4:])
                if mv in PROTECT_MOVES and not failed:
                    sides[s_idx][11] = min(3, sides[s_idx][11] + 1)
                else:
                    sides[s_idx][11] = 0
                if mv == "wish" and not failed:
                    sides[s_idx][9] = 2  # Decrements to 1 at start of next turn (heals end of next turn)
                elif mv in ("futuresight", "doomdesire") and not failed:
                    # Future Sight targets the opposing side (hits 2 turns later: 3 -> 2 -> 1 -> 0)
                    sides[1 - s_idx][10] = 3

        elif cmd == "-heal" and len(parts) >= 4:
            if any("wish" in p.lower() for p in parts[3:]):
                s_idx = _side_from_target(parts[2])
                if s_idx >= 0:
                    sides[s_idx][9] = 0

        elif cmd == "-status" and len(parts) >= 4:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0:
                st = _clean(parts[3])
                if st in ("tox", "slp"):
                    active_status[s_idx] = st
                    sides[s_idx][12] = 1
                else:
                    active_status[s_idx] = st
                    sides[s_idx][12] = 0

        elif cmd == "-curestatus" and len(parts) >= 3:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0:
                active_status[s_idx] = ""
                sides[s_idx][12] = 0

        elif cmd == "-damage" and len(parts) >= 5:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0 and active_status[s_idx] == "tox" and any("[from] psn" in p.lower() for p in parts[4:]):
                sides[s_idx][12] = min(8, sides[s_idx][12] + 1)

        elif cmd == "cant" and len(parts) >= 4:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0 and _clean(parts[3]) == "slp":
                active_status[s_idx] = "slp"
                sides[s_idx][12] = min(8, sides[s_idx][12] + 1)

        elif cmd == "-sidestart" and len(parts) >= 4:
            s_idx = _side_from_target(parts[2])
            if s_idx < 0:
                continue
            cond = _clean(parts[3])
            s = sides[s_idx]
            if cond == "stealthrock":
                s[0] = 1
            elif cond == "spikes":
                s[1] = min(3, s[1] + 1)
            elif cond == "toxicspikes":
                s[2] = min(2, s[2] + 1)
            elif cond == "stickyweb":
                s[3] = 1
            elif cond == "reflect":
                s[4] = 5
            elif cond == "lightscreen":
                s[5] = 5
            elif cond == "auroraveil":
                s[6] = 5
            elif cond == "tailwind":
                s[7] = 4
            elif cond == "safeguard":
                s[8] = 5

        elif cmd == "-sideend" and len(parts) >= 4:
            s_idx = _side_from_target(parts[2])
            if s_idx < 0:
                continue
            cond = _clean(parts[3])
            s = sides[s_idx]
            if cond == "stealthrock":
                s[0] = 0
            elif cond == "spikes":
                s[1] = 0
            elif cond == "toxicspikes":
                s[2] = 0
            elif cond == "stickyweb":
                s[3] = 0
            elif cond == "reflect":
                s[4] = 0
            elif cond == "lightscreen":
                s[5] = 0
            elif cond == "auroraveil":
                s[6] = 0
            elif cond == "tailwind":
                s[7] = 0
            elif cond == "safeguard":
                s[8] = 0

        elif cmd == "-swapsideconditions":
            # Court Change swaps side conditions [0..8], NOT active-mon protect/status or wish/future_sight.
            sides[0][:9], sides[1][:9] = sides[1][:9], sides[0][:9]

        elif cmd == "-weather" and len(parts) >= 3:
            if any(p == "[upkeep]" for p in parts[3:]):
                continue
            wid = WEATHER_IDS.get(_clean(parts[2]), 0)
            field[0] = wid
            field[1] = 5 if wid > 0 else 0

        elif cmd == "-fieldstart" and len(parts) >= 3:
            cond = _clean(parts[2])
            if cond in TERRAIN_IDS and TERRAIN_IDS[cond] > 0:
                field[2] = TERRAIN_IDS[cond]
                field[3] = 5
            elif cond == "trickroom":
                field[4] = 5
            elif cond == "gravity":
                field[5] = 5

        elif cmd == "-fieldend" and len(parts) >= 3:
            cond = _clean(parts[2])
            if cond in TERRAIN_IDS and field[2] == TERRAIN_IDS[cond]:
                field[2] = 0
                field[3] = 0
            elif cond == "trickroom":
                field[4] = 0
            elif cond == "gravity":
                field[5] = 0

        elif cmd == "-start" and len(parts) >= 4:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0:
                vol = normalize_volatile(parts[3], parts[4:])
                if vol is not None:
                    vols[s_idx] |= 1 << VOLATILE_BIT[vol]

        elif cmd == "-end" and len(parts) >= 4:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0:
                cond = _clean(parts[3])
                if cond in ("futuresight", "doomdesire"):
                    sides[s_idx][10] = 0
                vol = normalize_volatile(parts[3], parts[4:])
                if vol is not None:
                    vols[s_idx] &= ~(1 << VOLATILE_BIT[vol])

        elif cmd in ("switch", "drag", "faint") and len(parts) >= 3:
            s_idx = _side_from_target(parts[2])
            if s_idx >= 0:
                sides[s_idx][11] = 0  # Protect streak resets on switch/faint
                # Reset Toxic/Sleep counter on switch; if switching in already tox/slp, initialize to 1.
                cond_str = parts[4].lower() if len(parts) >= 5 else ""
                if " tox" in cond_str:
                    active_status[s_idx] = "tox"
                    sides[s_idx][12] = 1
                elif " slp" in cond_str:
                    active_status[s_idx] = "slp"
                    sides[s_idx][12] = 1
                else:
                    active_status[s_idx] = ""
                    sides[s_idx][12] = 0
                if cmd == "switch" and any("baton pass" in p.lower() for p in parts[3:]):
                    vols[s_idx] &= BATON_PASS_MASK
                else:
                    vols[s_idx] = 0

    return p1_name, p2_name, b"".join(turn_chunks)


def _rating_ok(battle_id, rating_str, min_rating):
    if "smogtours" in battle_id:
        return True
    if not rating_str:
        return False
    try:
        return int(rating_str) >= min_rating
    except ValueError:
        return False


def _process_parquet_shard(args):
    """Worker: extract all qualifying Gen 9 OU battles from one Parquet file."""
    parquet_path, min_rating = args
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["id", "formatid", "rating", "log"])
    ids = table["id"].to_pylist()
    fmts = table["formatid"].to_pylist()
    ratings = table["rating"].to_pylist()
    logs = table["log"].to_pylist()
    rows = []
    skipped = 0
    for bid, fmt, rat, log in zip(ids, fmts, ratings, logs):
        if fmt != "gen9ou" or not log or not _rating_ok(bid, rat, min_rating):
            skipped += 1
            continue
        p1, p2, packed = parse_raw_log(log)
        if not packed:
            skipped += 1
            continue
        rows.append((bid, p1, p2, zlib.compress(packed, level=1)))
    return Path(parquet_path).name, rows, skipped


def build_sidecar(parquet_dir, output_db, min_rating=1400, workers=4):
    parquet_files = sorted(Path(parquet_dir).glob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {parquet_dir}")
    output_db = Path(output_db)
    output_db.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = output_db.with_suffix(output_db.suffix + ".tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("CREATE TABLE battles (id TEXT PRIMARY KEY, p1 TEXT, p2 TEXT, data BLOB)")

    t0 = time.monotonic()
    total_saved = 0
    total_skipped = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for idx, (fname, rows, skipped) in enumerate(
            pool.map(_process_parquet_shard, [(str(p), min_rating) for p in parquet_files]),
            start=1,
        ):
            if rows:
                conn.executemany("INSERT OR REPLACE INTO battles (id, p1, p2, data) VALUES (?, ?, ?, ?)", rows)
                conn.commit()
            total_saved += len(rows)
            total_skipped += skipped
            print(
                f"[{idx:2d}/{len(parquet_files)}] {fname}: +{len(rows):,} battles "
                f"(total={total_saved:,}, skipped={total_skipped:,}, {time.monotonic() - t0:.1f}s)",
                flush=True,
            )

    conn.close()
    tmp_db.replace(output_db)
    size_mb = output_db.stat().st_size / (1024 * 1024)
    print(f"Sidecar complete: {output_db} ({total_saved:,} battles, {size_mb:.1f} MB in {time.monotonic() - t0:.1f}s)")
    return total_saved


def main():
    parser = argparse.ArgumentParser(description="Build exact R1 sidecar SQLite DB from metamon-raw-replays Parquet files")
    parser.add_argument("--parquet-dir", default="data/raw-replays")
    parser.add_argument("--output", default="data/raw-replays/sidecar.sqlite")
    parser.add_argument("--min-rating", type=int, default=1400)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    build_sidecar(args.parquet_dir, args.output, min_rating=args.min_rating, workers=args.workers)
