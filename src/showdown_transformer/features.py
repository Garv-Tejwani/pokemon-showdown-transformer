"""Version 1 observation, kept so its checkpoint stays usable, plus the shared action slots."""

import hashlib
import re
from functools import lru_cache

import numpy as np

TOKENS = 18
VOCABULARY = 8192


def identifier(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


@lru_cache(maxsize=100000)
def token(value):
    if not value:
        return 0
    digest = hashlib.blake2b(value.encode(), digest_size=8).digest()
    return 1 + int.from_bytes(digest, "little") % (VOCABULARY - 1)


def sorted_options(state):
    moves = sorted(state.get("player_active_pokemon", {}).get("moves", []),
                   key=lambda move: identifier(move["name"]))
    switches = sorted(state.get("available_switches", []),
                      key=lambda pokemon: identifier(pokemon["name"]))
    return moves[:4], switches[:5]


def candidate_mask(state):
    """Replay candidates are approximate. Live requests supply exact legality."""
    mask = np.zeros(13, dtype=np.bool_)
    moves, switches = sorted_options(state)
    if not state.get("forced_switch"):
        mask[:len(moves)] = True
        if state.get("can_tera"):
            mask[9:9 + len(moves)] = True
    mask[4:4 + len(switches)] = True
    return mask
