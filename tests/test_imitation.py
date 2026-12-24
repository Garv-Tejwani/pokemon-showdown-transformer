"""Training data and the network."""

import numpy as np
import pytest
import torch

from showdown_transformer.training import backfill
from showdown_transformer.training import imitate as I
from showdown_transformer.training import replay_stream as R
from showdown_transformer.policy import BigPolicy, load_big, pack_model


@pytest.fixture(scope="module")
def table(games):
    seats = [s for g in games[:4] for s in R.decode(g, I.Counter())]
    return I.join([I.merge(seats[:3]), I.merge(seats[3:])])


def test_future_never_reaches_earlier_inputs(games):
    checked = 0
    for g in games:
        lines = R.clean(g["log"])
        cut = [k for k, l in enumerate(lines) if l.startswith("|turn|")][6]
        for seat in (0, 1):
            try:
                sets, locks = backfill.complete(lines, seat, g["id"])       # the player's own team is known to them
            except backfill.Unusable:
                continue
            a = R.decode_seat(lines, seat, sets, locks, 1500, keep_all=True)
            b = R.decode_seat(lines[:cut + 1], seat, sets, locks, 1500, keep_all=True)
            n = len(b["action"])
            assert n >= 5
            for k in a["obs"]:
                assert np.array_equal(a["obs"][k][:n], b["obs"][k][:n]), k
            checked += 1
    assert checked >= 6


def test_labels_are_legal_choices(table):
    assert table["mask"][np.arange(len(table["action"])), table["action"]].all()
    assert set(np.unique(table["outcome"])) <= {-1., 0., 1.}


def test_batch_keeps_each_decisions_own_history(table):
    rows = np.sort(np.random.default_rng(1).permutation(len(table["action"]))[:40])
    b = I.pick(table, rows, torch.device("cpu"))
    for j, r in enumerate(rows):
        n, first = int(table["count"][r]), int(table["first"][table["seat"][r]])
        s = int(b["turn_start"][j])
        assert np.array_equal(b["turns_cat"][s:s + n].numpy(), table["cat"][first:first + n])


def test_held_out_games_are_never_trained_on():
    n = 500
    rng = np.random.default_rng(0)
    index = dict(rating1=rng.integers(1000, 2000, n), rating2=rng.integers(1000, 2000, n), when=np.full(n, 1.75e9), held_out=rng.random(n) < .2)
    got, strong = I.order(index)
    assert not index["held_out"][got].any() and len(set(got)) == len(got) == (~index["held_out"]).sum()
    assert index["held_out"][I.held_out(index)].all()
    assert (np.maximum(index["rating1"], index["rating2"])[got[:strong]] >= 1600).all()


def test_history_changes_the_answer_and_saving_keeps_it(table, tmp_path):
    from showdown_transformer.model import TeamConfigV3
    torch.manual_seed(0)
    net = BigPolicy(TeamConfigV3(width=60, layers=9, heads=10)).eval()
    b = I.pick(table, np.flatnonzero(table["count"] > 5)[:8], torch.device("cpu"))
    logits, value, aux = net.outputs(b)
    again = net.heads(b)
    assert torch.allclose(logits, again[0]) and torch.allclose(value, again[1])
    torch.nn.init.normal_(net.turn_in.weight)
    assert not torch.allclose(net.heads(b)[1], net.heads(dict(b, turn_count=b["turn_count"] * 0))[1])
    torch.save(pack_model(net), tmp_path / "x.pt")
    assert torch.equal(load_big(tmp_path / "x.pt")[0].heads(b)[0], net.heads(b)[0])
    loss, *_ = I.losses(net, b, torch.device("cpu"))
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for n, p in net.named_parameters())


def test_plays_as_a_1900_player(table):
    from showdown_transformer.model import TeamConfigV3
    torch.manual_seed(0)
    net = BigPolicy(TeamConfigV3(width=60, layers=9, heads=10)).eval()
    b = I.pick(table, np.arange(6), torch.device("cpu"))
    obs = {"field_num": b["field_num"][0].numpy().copy()}
    R.set_rating(obs, 1900)
    want = net.heads(dict(b, field_num=torch.tensor(obs["field_num"])[None].expand(6, -1).where(torch.zeros(6, 1, dtype=torch.bool), b["field_num"].clone().index_copy_(1, torch.tensor(R.R), torch.tensor(obs["field_num"][R.R])[None].expand(6, -1)))))
    net.play = True
    assert torch.allclose(net.heads(b)[0], want[0]) and not net.training


def test_long_battles_still_see_every_turn(table, monkeypatch):
    from showdown_transformer.model import TeamConfigV3
    torch.manual_seed(0)
    net = BigPolicy(TeamConfigV3(width=60, layers=9, heads=10)).double().eval()
    rows = np.sort(np.concatenate((np.argsort(table["count"])[-6:], np.argsort(table["count"])[:6])))

    def run(near):
        monkeypatch.setattr(I, "NEAR", near)
        b = {k: v.double() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in I.pick(table, rows, torch.device("cpu")).items()}
        plain = {k: v for k, v in b.items() if k not in ("turn_far", "turn_near")}
        net.zero_grad()
        net.heads(b)[1].square().sum().backward()
        split = net.heads(b)[1].detach(), net.lookups[1].kv.weight.grad.clone(), len(b["turn_far"])
        return split, net.heads(plain)[1].detach()

    (a, ga, n), whole = run(8)
    (c, gc, m), _ = run(512)
    assert n >= 4 and m == 0
    assert torch.allclose(a, whole) and torch.allclose(c, whole) and torch.allclose(ga, gc)


def test_winner_is_learned_only_from_the_chosen_decisions(table):
    from showdown_transformer.model import TeamConfigV3
    torch.manual_seed(0)
    net = BigPolicy(TeamConfigV3(width=60, layers=9, heads=10))
    rows, cpu = np.arange(min(64, len(table["action"]))), torch.device("cpu")
    plain = I.losses(net, I.pick(table, rows, cpu), cpu)[2]
    every = I.losses(net, I.pick(dict(table, judge=np.ones(len(table["action"]), np.float32)), rows, cpu), cpu)[2]
    assert torch.allclose(plain, every, atol=1e-5)
    judge = np.zeros(len(table["action"]), np.float32)
    judge[rows[:5]] = 1
    some = dict(table, judge=judge)
    a = I.losses(net, I.pick(some, rows, cpu), cpu)
    flipped = dict(some, outcome=np.where(judge > 0, table["outcome"], -table["outcome"]))
    b = I.losses(net, I.pick(flipped, rows, cpu), cpu)
    assert torch.equal(a[2], b[2])                                      # the other answers are never looked at
    assert I.losses(net, I.pick(dict(table, judge=0 * judge), rows, cpu), cpu)[2] == 0
