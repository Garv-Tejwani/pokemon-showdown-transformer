"""Names, types and base species from the Pokémon Showdown 0.11.11 dex, loaded from `vocab_data.json`."""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
import json
from pathlib import Path
import re
import unicodedata
from typing import Any

ABSENT: int = 0
UNKNOWN: int = 1


EFFECTS: tuple[str, ...] = tuple(
    """substitute confusion taunt encore disable leech_seed yawn perish_song
curse attract torment salt_cure syrup_bomb throat_chop heal_block imprison no_retreat
trapped partially_trapped smack_down magnet_rise aqua_ring ingrain charge focus_energy
dragon_cheer tar_shot stockpile power_trick power_shift uproar glaive_rush type_change
type_add transformed mimic ability_suppressed flash_fire commanding must_recharge
charging locked_move focusing protect endure roost helping_hand center_of_attention
electrify destiny_bond lock_on minimize defense_curl slow_start neutralizing_gas
commanded paradox_boost""".split()
)


EFFECT_BITS: dict[str, tuple[int, int]] = {
    name: (i // 6, 1 << (i % 6)) for i, name in enumerate(EFFECTS)
}

_DEX_KINDS: tuple[str, ...] = ("move", "species", "ability", "item", "type")


@lru_cache(maxsize=8192)
def normalize_key(s: str) -> str:
    return re.sub("[^a-z0-9]", "", unicodedata.normalize("NFD", s).lower())


def _build_structures(
    data: Mapping[str, Any],
) -> tuple[
    tuple[str, ...],
    dict[str, int],
    dict[str, list[str]],
    dict[int, tuple[int, ...]],
    dict[str, int],
    dict[str, str],
]:
    dex = data["dex"]
    events = tuple(data["events"])
    effects = tuple(data["effects"])
    extra_effects = tuple(data["extra_effects"])

    names: dict[str, list[str]] = {
        k: sorted({str(entry[0]) for entry in dex[k]}) for k in _DEX_KINDS
    }
    names["event"] = sorted({normalize_key(s) for s in events})
    names["effect"] = sorted({normalize_key(s) for s in effects} | set(extra_effects))
    names["category"] = ["physical", "special", "status"]

    vocab_list = ["absent", "unknown", "unseen"] + [
        f"{kind}:{name}" for kind in names for name in names[kind]
    ]
    vocab = tuple(vocab_list)
    lookup: dict[str, int] = {key: i for i, key in enumerate(vocab)}
    for kind in _DEX_KINDS:
        for entry in dex[kind]:
            canonical = str(entry[0])
            name = str(entry[1])
            lookup[f"{kind}:{normalize_key(name)}"] = lookup[f"{kind}:{canonical}"]

    species_types: dict[int, tuple[int, ...]] = {}
    for entry in dex["species"]:
        sp_id = lookup.get(f"species:{normalize_key(str(entry[0]))}", UNKNOWN)
        types_raw = entry[2] or ()
        species_types[sp_id] = tuple(
            lookup.get(f"type:{normalize_key(str(t))}", UNKNOWN) for t in types_raw
        )

    move_priority: dict[str, int] = {
        str(entry[0]): int(entry[3]) for entry in dex["move"]
    }
    base_species: dict[str, str] = {
        str(k): str(v) for k, v in (data.get("base_species") or {}).items()
    }
    return vocab, lookup, names, species_types, move_priority, base_species


_DATA = json.loads(Path(__file__).with_name("vocab_data.json").read_text(encoding="utf-8"))
VOCAB, _LOOKUP, _NAMES, SPECIES_TYPES, MOVE_PRIORITY, BASE_SPECIES = _build_structures(
    _DATA
)


@lru_cache(maxsize=8192)
def id_for(kind: str, name: str | None) -> int:
    """Return vocabulary ID for `(kind, name)`; `None -> UNKNOWN`, `'' -> ABSENT`."""
    if name is None:
        return UNKNOWN
    if name == "":
        return ABSENT
    return _LOOKUP.get(f"{kind}:{normalize_key(name)}", UNKNOWN)


@lru_cache(maxsize=4096)
def base_species_id(name: str) -> str:
    """Return canonical Gen 9 baseSpecies ID (e.g. 'Slowking-Galar' -> 'slowking')."""
    key = normalize_key(name)
    if key in BASE_SPECIES:
        return BASE_SPECIES[key]
    sp_idx = id_for("species", name)
    if sp_idx >= 3 and VOCAB[sp_idx].startswith("species:"):
        canonical = VOCAB[sp_idx].split(":", 1)[1]
        if canonical in BASE_SPECIES:
            return BASE_SPECIES[canonical]
        return canonical
    return key
