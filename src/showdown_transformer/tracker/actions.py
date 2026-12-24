"""Names of the kinds of request the engine can make."""

from __future__ import annotations


def normalize_request_kind(request_kind: str | int | None) -> str:
    """Normalize Battle/ChannelSession/numeric request kind to canonical string."""
    if isinstance(request_kind, int) and not isinstance(request_kind, bool):
        mapping = {0: "wait", 1: "team_preview", 2: "move", 3: "force_switch"}
        if request_kind not in mapping:
            raise ValueError(f"Unknown numeric request_kind: {request_kind!r}")
        return mapping[request_kind]
    if request_kind is None:
        return "wait"
    key = str(request_kind).strip().lower()
    aliases = {
        "": "wait",
        "none": "wait",
        "wait": "wait",
        "teampreview": "team_preview",
        "team_preview": "team_preview",
        "move": "move",
        "switch": "force_switch",
        "force_switch": "force_switch",
        "forceswitch": "force_switch",
    }
    if key not in aliases:
        raise ValueError(f"Unknown request_kind: {request_kind!r}")
    return aliases[key]
