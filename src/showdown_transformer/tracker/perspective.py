"""What a replay shows about each Pokémon, seen from one player's side."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import numpy as np

from .vocab import ABSENT, EFFECT_BITS, SPECIES_TYPES, UNKNOWN, base_species_id, id_for, normalize_key

_SIDES = ("p1", "p2")

_NOISE_COMMANDS = frozenset(
    {"", "t:", "j", "l", "n", "N", "c", "c:", "chat", "raw", "html", "uhtml", "inactive", "inactiveoff", "player", "seed"}
)


def _clamp(val: float, lo: float = -1.0, hi: float = 1.0) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _numeric(values: Sequence[float | bool | None]) -> np.ndarray:
    """Encode up to 56 bounded measurements followed by 56 known-value flags."""
    row = np.zeros(112, dtype=np.float32)
    n = min(56, len(values))
    for idx in range(n):
        v = values[idx]
        if v is not None:
            row[idx] = _clamp(float(v), -1.0, 1.0)
            row[56 + idx] = 1.0
    return row


def _speed_bounds_for_base(base_speed: int, level: int) -> tuple[int, int]:
    return (
        (2 * base_speed * level // 100 + 5) * 9 // 10,
        ((2 * base_speed + 94) * level // 100 + 5) * 11 // 10,
    )


@lru_cache(maxsize=8192)
def _pokemon(
    species: str | None,
    types: tuple[str, ...],
    tera: str | None,
    item: str | None,
    ability: str | None,
    moves: tuple[int, ...],
    active: bool,
    fainted: bool,
    hp: int | None,
    maximum: int | None,
    public: bool,
    level: int | None,
    status: int | None,
    status_turns: int | None,
    boosts: tuple[int, ...],
    base: tuple[int, ...],
    stats: tuple[int | None, ...],
    tera_used: bool,
    can_tera: bool | None,
    revealed: bool | None,
    turns: int | None,
    protect: int,
    trapped: bool | None,
    maybe_trapped: bool | None,
    effects: tuple[str, ...],
    speed: tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray]:
    sid = id_for("species", species)
    original = SPECIES_TYPES.get(sid, ())
    if not original:
        original = (UNKNOWN, UNKNOWN)
    current = tuple(id_for("type", t) for t in types) or (UNKNOWN, UNKNOWN)
    cat = np.array(
        [
            sid,
            original[0],
            original[1] if len(original) > 1 else ABSENT,
            current[0],
            current[1] if len(current) > 1 else ABSENT,
            id_for("type", tera),
            id_for("item", item),
            id_for("ability", ability),
            *moves,
        ],
        dtype=np.int64,
    )
    pct = min(1.0, max(0.0, hp / maximum)) if maximum and hp is not None else None
    low = min(1.0, max(0.0, (hp - 1) / maximum)) if public and pct is not None else pct
    if stats and len(stats) > 4 and stats[4] is not None:
        speed = (stats[4], stats[4])
    if not speed and base and len(base) > 5 and level:
        speed = _speed_bounds_for_base(base[5], level)

    vals: list[float | bool | None] = [
        active,
        fainted,
        pct,
        low,
        min(maximum, 1000) / 1000.0 if not public and maximum else None,
        min(level, 100) / 100.0 if level else None,
        tera_used,
        can_tera,
        revealed,
        None if turns is None else min(max(turns, 0), 50) / 50.0,
        min(max(protect, 0), 10) / 10.0,
        trapped,
        maybe_trapped,
        min(max(status, 0), 6) / 6.0 if status is not None else None,
        min(max(status_turns, 0), 16) / 16.0 if status_turns is not None else None,
        len(types) > 2,
    ]
    vals.extend(max(-6, min(6, b)) / 6.0 for b in boosts)
    vals.extend((min(max(b, 0), 255) / 255.0 for b in base) if base else [None] * 6)
    vals.extend(
        (None if v is None else min(max(v, 0), 1000) / 1000.0 for v in stats)
        if stats
        else [None] * 5
    )
    vals.extend(
        (min(max(speed[0], 0), 1000) / 1000.0, min(max(speed[1], 0), 1000) / 1000.0)
        if speed
        else (None, None)
    )
    vals.extend((status == i if status is not None else None) for i in range(7))
    groups = [0] * 10
    for effect in effects:
        i, bit = EFFECT_BITS.get(effect, (9, 32))
        groups[i] |= bit
    vals.extend(min(g, 63) / 63.0 for g in groups)
    vals.extend(
        (
            None if item is None else item != "",
            None if ability is None else ability != "",
            tera is not None,
        )
    )
    return cat, _numeric(vals)


def _find_mon_slot(team: Sequence[Mapping[str, Any] | None], detail: str) -> int:
    sp_raw = detail.split(",")[0].strip()
    sp_key = normalize_key(sp_raw)
    exact = [
        j
        for j, m in enumerate(team[:6])
        if m is not None and normalize_key(str(m.get("species") or "")) == sp_key
    ]
    if len(exact) == 1:
        return exact[0]
    base_target = base_species_id(sp_raw)
    base_matches = [
        j
        for j, m in enumerate(team[:6])
        if m is not None
        and base_species_id(str(m.get("species") or "").removesuffix("-*")) == base_target
    ]
    if len(base_matches) == 1:
        return base_matches[0]
    return -1


def _filter_replay_lines(log: str) -> list[str]:
    out: list[str] = []
    for line in log.splitlines():
        if not line.startswith("|"):
            continue
        parts = line.split("|", 2)
        cmd = parts[1] if len(parts) > 1 else ""
        if cmd in _NOISE_COMMANDS:
            continue
        if cmd == "rule":
            line = line.replace("Pokémon", "Pokemon")
        out.append(line)
    return out


def _pre_switch_side(ln: str) -> str | None:
    parts = ln.split("|")
    if len(parts) < 4 or parts[2][:2] not in _SIDES:
        return None
    cmd = parts[1]
    if cmd == "-end" and (
        any(arg == "[silent]" for arg in parts[4:])
        or parts[3].startswith("ability: ")
    ):
        return parts[2][:2]
    if cmd == "-curestatus" and any(arg == "[msg]" for arg in parts[4:]):
        return parts[2][:2]
    return None
