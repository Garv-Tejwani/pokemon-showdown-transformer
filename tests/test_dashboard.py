import json
import os
import subprocess
import time

from showdown_transformer.training import dashboard as P


def ended():
    p = subprocess.Popen(["true"])
    p.wait()
    return p.pid


def test_never_says_running_when_it_is_not():
    now = time.time()
    ok = dict(state="running", pid=os.getpid(), when=now - 20)
    assert P.health(ok, now)[:2] == ("good", "Running")
    assert P.health({**ok, "pid": ended()}, now)[:2] == ("bad", "Stopped")
    assert P.health({**ok, "when": now - 3600}, now)[:2] == ("bad", "Stuck")
    assert P.health({**ok, "state": "crashed", "why": "x"}, now)[:2] == ("bad", "Crashed")
    assert P.health({**ok, "state": "paused"}, now)[1] == "Paused"
    assert P.health({**ok, "state": "finished"}, now)[1] == "Finished"
    assert P.health({}, now)[1] == "Not started"


def row(i, agree, nll):
    x = dict(n=1800, agree=agree, nll=nll, winner=66.)
    return {"step": i, "seen": i * 500_000, "when": 1800. * i, "1800+": x, "1600-1799": x, "under 1600": x, "all": x}


def test_trend():
    assert P.trend([row(1, 40, 1.5)])[1] == "Too early"
    assert P.trend([row(i, 40 + i, 1.5 - i * .05) for i in range(6)])[1] == "Yes"
    assert P.trend([row(i, 50, 1.2) for i in range(6)])[1] == "Flat"
    assert P.trend([row(i, 50 - i, 1.2 + i * .05) for i in range(6)])[1] == "Getting worse"


def test_page_on_empty_and_full_runs(tmp_path):
    assert "Not started" in P.page(tmp_path, power=(80, True))
    (tmp_path / "status.json").write_text(json.dumps(dict(state="running", pid=os.getpid(), when=time.time(), step=9, seen=3_000_000, total=100_000_000, per_s=300)))
    (tmp_path / "checks.jsonl").write_text("".join(json.dumps(row(i, 40 + i, 1.5 - i * .05)) + "\n" for i in range(6)) + '{"half')
    (tmp_path / "ladder/imitation").mkdir(parents=True)
    (tmp_path / "ladder/imitation/events.jsonl").write_text("".join(json.dumps(x) + "\n" for i in range(5) for x in (
        dict(event="finished", game=i, score=i % 2), dict(event="rating", game=i, before=1400, after=1400 + i))))
    text = P.page(tmp_path, power=(50, False))
    assert "Running" in text and "Plug the Mac in" in text and "2 of 5" in text and "<polyline" in text
