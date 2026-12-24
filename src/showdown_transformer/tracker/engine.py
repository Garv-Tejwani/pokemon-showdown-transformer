"""One battle in the patched pikapro 0.3.0 engine, which follows Pokémon Showdown 0.11.11."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from typing import Any

import numpy as np
import pikapro

from .actions import normalize_request_kind

PINNED_PIKAPRO_VERSION: str = "0.3.0"
PINNED_GEN9OU_REFERENCE: str = "pokemon-showdown@0.11.11"


def assert_patched_pikapro() -> None:
    """Ensure the installed `pikapro` wheel includes the pinned Gen 9 OU patch."""
    ref = getattr(pikapro, "GEN9OU_REFERENCE", None)
    ver = getattr(pikapro, "__version__", None)
    if ref != PINNED_GEN9OU_REFERENCE or ver != PINNED_PIKAPRO_VERSION:
        raise RuntimeError(
            f"Expected pikapro=={PINNED_PIKAPRO_VERSION} with "
            f"GEN9OU_REFERENCE=={PINNED_GEN9OU_REFERENCE!r}, got version={ver!r}, "
            f"GEN9OU_REFERENCE={ref!r}. Rebuild with `bash setup.sh`."
        )


@dataclass(slots=True)
class BattleStepDelta:
    logs_by_side: tuple[list[str], list[str]]
    spectator_logs: list[str]
    requests: tuple[dict[str, Any] | None, dict[str, Any] | None]
    request_kinds: tuple[str, str]
    turn: int
    over: bool
    winner: int | None
    corrected: bool = False
    corrected_seats: tuple[int, ...] = ()
    routed_to_bridge: bool = False


class RustBattle:
    """Single Gen 9 OU battle backed by patched `pikapro` 0.3.0."""

    def __init__(
        self,
        teams: Sequence[str],
        seed: Sequence[int] | int,
        *,
        players: Sequence[str] = ("Agent1", "Agent2"),
    ) -> None:
        assert_patched_pikapro()
        if len(teams) != 2:
            raise ValueError(f"Expected 2 teams, got {len(teams)}")
        self.teams: tuple[str, str] = (str(teams[0]), str(teams[1]))
        self.seed: tuple[int, ...] | int = (
            int(seed) if isinstance(seed, (int, np.integer)) else tuple(int(x) for x in seed)
        )
        self.players: tuple[str, str] = (str(players[0]), str(players[1]))
        self._battle = pikapro.Battle(
            "gen9ou",
            list(self.teams),
            self.seed,
            players=list(self.players),
        )
        self.committed_history: list[tuple[str | None, str | None]] = []
        self._partial_orders: list[str | None] = [None, None]
        self._initial_logs: tuple[list[str], list[str]] = (
            list(self._battle.log("p1", 0)),
            list(self._battle.log("p2", 0)),
        )
        self._initial_spectator: list[str] = list(self._battle.log("spectator", 0))
        self._last_event_count: int = int(self._battle.event_count)

    @property
    def turn(self) -> int:
        return int(self._battle.turn)

    @property
    def over(self) -> bool:
        return bool(self._battle.over)

    @property
    def winner(self) -> int | None:
        w = self._battle.winner
        return int(w) if w is not None else None

    @property
    def event_count(self) -> int:
        return int(self._battle.event_count)

    def request_kind(self, seat: int) -> str:
        return normalize_request_kind(self._battle.request_kind(seat))

    def request_dict(self, seat: int) -> dict[str, Any] | None:
        raw = self._battle.request_json(seat)
        if not raw:
            return None
        return dict(json.loads(raw))

    def initial_delta(self) -> BattleStepDelta:
        reqs = (self.request_dict(0), self.request_dict(1))
        kinds = (self.request_kind(0), self.request_kind(1))
        return BattleStepDelta(
            logs_by_side=(list(self._initial_logs[0]), list(self._initial_logs[1])),
            spectator_logs=list(self._initial_spectator),
            requests=reqs,
            request_kinds=kinds,
            turn=self.turn,
            over=self.over,
            winner=self.winner,
        )

    def _capture_logs(self, before: int) -> tuple[tuple[list[str], list[str]], list[str]]:
        p1 = list(self._battle.log("p1", before))
        p2 = list(self._battle.log("p2", before))
        spec = list(self._battle.log("spectator", before))
        return (p1, p2), spec

    def view(self, seat: int) -> dict[str, Any]:
        return dict(self._battle._view(seat))

    def step(self, orders: Sequence[str | None]) -> BattleStepDelta:
        if len(orders) != 2:
            raise ValueError(f"Expected 2 orders, got {len(orders)}")
        before = int(self._battle.event_count)
        submitted_now: list[str | None] = [None, None]
        for s in (0, 1):
            cmd = orders[s]
            if cmd is None or self.request_kind(s) == "wait":
                continue
            try:
                self._battle.submit(s, cmd)
                submitted_now[s] = cmd
                self._partial_orders[s] = cmd
            except ValueError as exc:
                if "Unavailable choice" in str(exc):
                    reqs = (self.request_dict(0), self.request_dict(1))
                    kinds = (self.request_kind(0), self.request_kind(1))
                    corrected_seats = tuple(
                        seat for seat in (0, 1) if kinds[seat] != "wait"
                    )
                    return BattleStepDelta(
                        logs_by_side=([], []),
                        spectator_logs=[],
                        requests=reqs,
                        request_kinds=kinds,
                        turn=self.turn,
                        over=self.over,
                        winner=self.winner,
                        corrected=True,
                        corrected_seats=corrected_seats,
                    )
                raise

        full_orders = (self._partial_orders[0], self._partial_orders[1])
        self.committed_history.append(full_orders)
        self._partial_orders = [None, None]
        logs_by_side, spec = self._capture_logs(before)
        self._last_event_count = int(self._battle.event_count)
        reqs = (self.request_dict(0), self.request_dict(1))
        kinds = (self.request_kind(0), self.request_kind(1))
        return BattleStepDelta(
            logs_by_side=logs_by_side,
            spectator_logs=spec,
            requests=reqs,
            request_kinds=kinds,
            turn=self.turn,
            over=self.over,
            winner=self.winner,
            corrected=False,
        )

    def fork_branch(
        self,
        learner_seat: int,
        alt_command: str,
        opp_command: str | None,
    ) -> tuple[bool, str | None, dict[str, Any] | None, str]:
        if learner_seat not in (0, 1):
            raise ValueError(f"learner_seat must be 0 or 1, got {learner_seat!r}")
        counter = self._battle.fork()
        opp_seat = 1 - learner_seat
        try:
            if opp_command is not None and normalize_request_kind(counter.request_kind(opp_seat)) != "wait":
                counter.submit(opp_seat, opp_command)
            counter.submit(learner_seat, alt_command)
        except ValueError as exc:
            if "Unavailable choice" in str(exc):
                return False, "unavailable_choice", None, "unavailable_choice"
            raise
        stopped_at = "over" if counter.over else normalize_request_kind(counter.request_kind(learner_seat))
        return True, None, dict(counter._view(learner_seat)), stopped_at
