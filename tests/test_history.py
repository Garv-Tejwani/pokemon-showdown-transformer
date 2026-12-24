"""The lookups over past turns: identical start, no peeking ahead, and turn records that say what happened."""
import numpy as np
import pytest
import torch

from showdown_transformer.training.batching import upload
from showdown_transformer.training.selfplay import advantages, choose
from showdown_transformer import vocabulary
from showdown_transformer.model import TeamConfigV3, TeamPolicyV3
from showdown_transformer.observation import SHAPES_V3
from showdown_transformer.vocabulary import index
from showdown_transformer.history import TurnLog, convert

CPU = torch.device("cpu")


def positions(n=5, turns=7):
    r, o = np.random.default_rng(3), {}
    for k, (shape, kind) in SHAPES_V3.items():
        o[k] = (r.integers(0, 60, (n, *shape)).astype(kind) if kind == np.int16 else np.ones((n, *shape), bool) if kind == np.bool_
                else r.random((n, *shape)).astype(np.float32))
    o.update(turns_cat=r.integers(0, 60, (turns, 8)).astype(np.int16), turns_num=r.random((turns, 16)).astype(np.float32),
             turn_start=np.zeros(n, int), turn_count=np.arange(n))
    return o


@pytest.fixture(scope="module")
def nets(tmp_path_factory):
    torch.manual_seed(0)
    old, path = TeamPolicyV3(TeamConfigV3(width=48, layers=8, heads=6)).eval(), tmp_path_factory.mktemp("old") / "old.pt"
    torch.save(dict(feature_version=3, vocabulary=vocabulary.DIGEST, config=vars(old.config).copy(), model=old.state_dict()), path)
    new, awake = convert(path).eval(), convert(path).eval()
    torch.manual_seed(1)
    for look in awake.lookups:
        torch.nn.init.normal_(look.out.weight, std=.05)
    return old, new, awake


def run(net, o):
    with torch.no_grad():
        return net.heads(upload(o, CPU))


def test_starts_identical(nets):
    old, new, _ = nets
    o = positions()
    with torch.no_grad():
        want = old(upload({k: o[k] for k in SHAPES_V3}, CPU))
    for a, b in zip(run(new, o), want):
        assert torch.allclose(a, b, atol=2e-5)


def test_sees_every_past_turn_and_no_future_turn(nets):
    o = positions()
    before = run(nets[2], o)[0]
    for t in range(7):
        changed = dict(o, turns_num=o["turns_num"].copy())
        changed["turns_num"][t] += 3
        moved = (run(nets[2], changed)[0] - before).abs().amax(1) > 1e-4
        assert moved.tolist() == [t < n for n in range(5)]


def test_batching_changes_nothing(nets):
    o = positions()
    full = run(nets[2], o)[0]
    for i in range(5):
        one = {k: v if k.startswith("turns_") else v[i:i + 1] for k, v in o.items()}
        assert torch.allclose(run(nets[2], one)[0][0], full[i], atol=2e-5)


def test_turn_record():
    log = TurnLog(1)
    for line in ("|switch|p1a: A|Kingambit, M|100/100", "|switch|p2a: B|Great Tusk|300/300", "|turn|1", "|move|p2a: B|Headlong Rush|p1a: A",
                 "|-damage|p1a: A|0 fnt", "|faint|p1a: A", "|switch|p1a: C|Gholdengo|100/100", "|turn|2", "|move|p1a: C|Recover|p1a: C"):
        log.feed(line)
    assert len(log) == 1                                             # turn 2 is not over
    row, num = log.cat[0], log.num[0]
    assert row[:4] == [index("species", "greattusk"), index("move", "headlongrush"), index("species", "kingambit"), 0]
    assert row[6:] == [index("species", "greattusk"), index("species", "gholdengo")]
    assert num[2:6] == [0, 0, 0, 1] and num[6:10] == [1, 1, 1, 1] and num[10:12] == [0, 1] and num[14:] == [1, 0]


def test_advantages_and_sampling():
    assert np.allclose(advantages(np.array([0., 0.], np.float32), 1.), [.95, 1.])
    adv = np.random.default_rng(0).normal(size=20000)
    got = [(adv[i] * w[i]).sum() / len(adv) for i, w in (choose(adv, np.random.default_rng(s)) for s in range(20))]
    assert abs(np.mean(got) - adv.mean()) < .005
