import math
import numpy as np
from showdown_transformer.training import imitate as I


def curve(f, upto, every=2_500_000):
    return [dict(seen=n, all=dict(nll=f(n))) for n in range(every, upto + 1, every)]


def when(f, upto=100_000_000):
    c = curve(f, upto)
    return next((c[k - 1]["seen"] for k in range(1, len(c) + 1) if I.flat(c[:k])), None)


def test_it_stops_only_once_gains_are_small():
    assert when(lambda n: 1.7 - n / 1e8) is None                       # still gaining .1 per ten million
    assert when(lambda n: 1.2) == 22_500_000                           # never before the floor, and it needs two checks
    # 1 + 2/millions gains 20 / (N (N - 10)) over its last ten million: under .005 from N = 68.4, so the second check is 72.5
    assert when(lambda n: 1 + 2e6 / n) == 72_500_000
    bump = lambda n: 1.7 - n / 1e8 + (.2 if n == 40_000_000 else 0)     # one bad check is not enough
    assert when(bump) is None


def test_closing_stretch_starts_where_the_rate_was_and_ends_low():
    cool = {"from": 40_000_000, "to": 46_000_000, "rate": 2e-4}
    r = [I.cooling(cool, n) for n in np.linspace(40e6, 46e6, 20)]
    assert math.isclose(r[0], 2e-4) and math.isclose(r[-1], 1e-5) and all(a > b for a, b in zip(r, r[1:]))


def test_many_workers_keep_the_same_order():
    L = object.__new__(I.Loader); asked = []
    L.order, L.jobs, L.blocks, L.ahead = np.arange(I.BLOCK * 6), {}, 6, 3
    L.ask = lambda p: asked.append(int(p[0]) // I.BLOCK) or p; L.collect = lambda p: p
    assert [int(L.block(b)[0]) // I.BLOCK for b in range(6)] == list(range(6)) and asked == list(range(6))
