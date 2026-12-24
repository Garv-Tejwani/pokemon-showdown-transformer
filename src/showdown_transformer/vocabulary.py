"""Explicit token vocabulary. Every known name has its own index, with no hashing.

Tokens are prefixed by field ("item:leftovers"), so a move and an effect that share
a name stay distinct. Index 0 is padding and index 1 is an unseen name.
Checkpoints store its digest, because changing the vocabulary makes them unusable.
"""

import hashlib
import json
from pathlib import Path

PATH = Path(__file__).with_name("vocabulary.json")
NAMES = json.loads(PATH.read_text())
INDEX = {name: index for index, name in enumerate(NAMES)}
DIGEST = hashlib.sha256("\n".join(NAMES).encode()).hexdigest()[:16]


def index(field, value):
    return INDEX.get(f"{field}:{value}", 1) if value else 0
