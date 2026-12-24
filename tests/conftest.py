"""Test games are played here by two random players, so no human replays need to be shipped."""
from pathlib import Path
import random

import pytest

from showdown_transformer.tracker.engine import RustBattle
from showdown_transformer.training.pool import Seat

TEAMS = [p.read_text() for p in sorted((Path(__file__).parents[1] / "teams").glob("*.txt"))]


def play(n):
    """One game between random players, as a spectator would have saved it."""
    rng = random.Random(n)
    battle = RustBattle([TEAMS[n % 3], TEAMS[(n + 1) % 3]], (1, 2, 3, n))
    delta, log, seats = battle.initial_delta(), [], [Seat(f"test-{n}", s) for s in (0, 1)]
    for _ in range(600):
        log += delta.spectator_logs
        if delta.over:
            break
        orders = [None, None]
        for s, seat in enumerate(seats):
            seat.logs += delta.logs_by_side[s]
            seat.read()
            request = delta.requests[s]
            if not request or request.get("wait"):
                continue
            seat.view.parse_request(request)
            orders[s] = "team 123456" if request.get("teamPreview") else rng.choice(list(seat.position(request)[1].values()))
        delta = battle.step(orders)
    players = [f"|player|p{s + 1}|Agent{s + 1}|1|{1500 + 100 * s}" for s in (0, 1)]
    return dict(id=f"gen9ou-{n}", log="\n".join(players + [x for x in log if not x.startswith("|player|")]))


@pytest.fixture(scope="session")
def games():
    return [play(n) for n in range(6)]
