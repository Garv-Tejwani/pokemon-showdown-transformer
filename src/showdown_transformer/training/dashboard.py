"""The live progress page. It only reads the run's files, so it cannot affect training.

    python -m showdown_transformer.training.dashboard RUN            write RUN/progress.html again every 30 seconds
    python -m showdown_transformer.training.dashboard RUN --once     write it once
"""
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

EVERY, STALE = 30, 15 * 60
LADDER, SELFPLAY_GOAL, CAP = "ladder", 150_000, 5.
e = html.escape


def lines(path):
    out = []
    if path.exists():
        for ln in path.read_text().splitlines():
            try:
                out.append(json.loads(ln))
            except ValueError:
                pass                                # a line still being written
    return out


def one(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def alive(pid):
    try:
        os.kill(int(pid), 0)
        return True
    except (OSError, TypeError, ValueError):
        return False


def battery():
    try:
        text = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None, True
    found = re.search(r"(\d+)%", text)
    return int(found[1]) if found else None, "Battery Power" not in text


def span(s):
    s = max(0, int(s))
    return f"{s}s" if s < 90 else f"{s // 60} min" if s < 5400 else f"{s / 3600:.1f} hours" if s < 172800 else f"{s / 86400:.1f} days"


def clock(t):
    return time.strftime("%a %-I:%M %p", time.localtime(t))


def health(st, now):
    """(level, headline, detail). Never says running unless the program exists and reported recently."""
    if not st:
        return "wait", "Not started", "Training has not started yet."
    state, age = st.get("state"), now - st.get("when", 0)
    if state in ("running", "starting"):
        if not alive(st.get("pid")):
            return "bad", "Stopped", f"The program ended without saying why, {span(age)} ago. Work up to the last save is safe."
        if age > STALE:
            return "bad", "Stuck", f"Still open, but no news for {span(age)}. The Mac may have been asleep."
        return ("good", "Running", f"Last news {span(age)} ago.") if state == "running" else ("wait", "Starting", "Loading games. This takes a few minutes.")
    if state == "paused":
        return "wait", "Paused", f"Reason: {st.get('why') or 'asked to stop'}. It continues from the same place."
    if state == "finished":
        return "good", "Finished", "This stage is done."
    return "bad", "Crashed", str(st.get("why") or "Unknown reason") + ". Work up to the last save is safe."


def trend(checks):
    """Compares the newest check with the one about two hours earlier."""
    key = lambda c: c.get("1800+") or c.get("all")
    good = [c for c in checks if key(c)]
    if len(good) < 3:
        return "wait", "Too early", "Needs three checks, one every 30 minutes."
    last, before = good[-1], good[max(0, len(good) - 5)]
    gain = key(last)["agree"] - key(before)["agree"]
    better = key(before)["nll"] - key(last)["nll"]
    text = f"Picks a strong player's move {key(last)['agree']:.1f}% of the time, {gain:+.1f} points in {span(last['when'] - before['when'])}."
    if better > .004:
        return "good", "Yes", text
    return ("bad", "Getting worse", text) if better < -.01 else ("wait", "Flat", text)


def chart(title, note, series, unit="%"):
    """One line chart. series: [(name, colour slot, [(x, y)], dashed level or None)]"""
    pts = [p for _, _, s in series for p in s]
    if not pts:
        return f"<section><h3>{e(title)}</h3><p class=note>{e(note)}</p><p class=empty>Nothing to show yet.</p></section>"
    W, H, L, B, T, Rr = 640, 220, 44, 26, 12, 120
    x0, x1 = min(p[0] for p in pts), max(p[0] for p in pts)
    y0, y1 = min(p[1] for p in pts), max(p[1] for p in pts)
    pad = max((y1 - y0) * .12, 1 if unit == "%" else 10)
    y0, y1, x1 = y0 - pad, y1 + pad, x1 if x1 > x0 else x0 + 1
    X = lambda v: L + (v - x0) / (x1 - x0) * (W - L - Rr)
    Y = lambda v: T + (y1 - v) / (y1 - y0) * (H - T - B)
    grid = "".join(f'<line class=grid x1={L} x2={W - Rr} y1={Y(v):.1f} y2={Y(v):.1f} /><text class=tick x={L - 6} y={Y(v) + 4:.1f} text-anchor=end>{v:.0f}</text>'
                   for v in (y0 + (y1 - y0) * f for f in (.1, .5, .9)))
    body, ends = "", sorted(((Y(s[-1][1]), n, c, s[-1][1]) for n, c, s in series if s))
    for n, c, s in series:
        if s:
            body += f'<polyline class="line s{c}" points="{" ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in s)}" />'
            body += "".join(f'<circle class="dot s{c}" cx={X(a):.1f} cy={Y(b):.1f} r=4><title>{e(n)}: {b:.1f}{unit}</title></circle>' for a, b in (s if len(s) <= 30 else s[-1:]))
    at = -99
    for y, n, c, v in ends:
        at = max(y, at + 15)
        body += f'<text class=end x={W - Rr + 10} y={at + 4:.1f}>{e(n)} {v:.0f}{unit}</text>'
    names = "".join(f'<span><i class="key s{c}"></i>{e(n)}</span>' for n, c, s in series if s) if len(series) > 1 else ""
    table = "".join(f"<tr><td>{e(n)}</td><td>{', '.join(f'{b:.1f}' for _, b in s[-12:])}</td></tr>" for n, _, s in series if s)
    return (f'<section><h3>{e(title)}</h3><p class=note>{e(note)}</p><div class=legend>{names}</div><svg viewBox="0 0 {W} {H}" role=img aria-label="{e(title)}">'
            f'{grid}{body}</svg><details><summary>Numbers</summary><table>{table}</table></details></section>')


def tile(name, level, value, detail):
    icon = dict(good="●", wait="◐", bad="▲")[level]
    return f'<div class="tile {level}"><span class=name>{e(name)}</span><b><i>{icon}</i> {e(value)}</b><p>{e(detail)}</p></div>'


def table(head, rows, empty):
    if not rows:
        return f"<p class=empty>{e(empty)}</p>"
    return "<table><tr>" + "".join(f"<th>{e(h)}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{e(str(v))}</td>" for v in r) + "</tr>" for r in rows) + "</table>"


def ladder(root):
    rows, lines_ = [], []
    for i, folder in enumerate(sorted((root / LADDER).glob("*"))) if (root / LADDER).exists() else []:
        ev = lines(folder / "events.jsonl")
        done = [x["score"] for x in ev if x.get("event") == "finished" and x.get("score") is not None]
        rated = [x["after"] for x in ev if x.get("event") == "rating"]
        if done:
            n, w = len(done), sum(done)
            rows.append((folder.name, f"{w:g} of {n}", f"{100 * w / n:.0f}% (give or take {196 * (max(w / n * (1 - w / n), .05) / n) ** .5:.0f})", rated[-1] if rated else "–", max(rated) if rated else "–"))
        if rated and i < 3:
            lines_.append((folder.name, i + 1, list(enumerate(rated, 1))))
    return rows, lines_


def page(root, now=None, power=None):
    now = now or time.time()
    st, checks, base = one(root / "status.json"), lines(root / "checks.jsonl"), one(root / "baseline.json")
    level, head, detail = health(st, now)
    charge, plugged = power or battery()
    seen, total, speed = st.get("seen", 0), st.get("total") or 1, st.get("per_s") or 0
    notes = one(root / "notes.json")                            # stage name, tonight's goal and what comes next, in plain words
    goal = notes.get("goal_decisions") or total
    share = min(1., seen / goal)
    done = f"{100 * share:.0f}%"
    finish = f"{notes.get('goal', 'This stage')}: about {clock(now + (goal - seen) / speed)}" if speed and head == "Running" and seen < goal else notes.get("goal", "") + (" reached" if seen >= goal else "")
    needs = [] if plugged else [f"Plug the Mac in. It is at {charge}% and training pauses at 20%."]
    if level == "bad":
        needs.append("Tell Claude training stopped.")
    needs += notes.get("needs", [])
    t = trend(checks)
    strong = lambda k: [(c["seen"] / 1e6, c[k]["agree"]) for c in checks if k in c]
    top = "".join((tile("Status", level, head, detail), tile(notes.get("stage", "Learning from human games"), "wait" if share < 1 else "good", done, finish or "Working out the finish time."),
                   tile("Is it getting better?", *t), tile("Needs you", "bad" if needs else "good", "Yes" if needs else "Nothing", " ".join(needs) or "Leave the lid open and the charger in.")))
    old = base.get("1800+", {}).get("agree")
    agree = chart("How often it picks the human's move", "On games it never trained on, by the player's rating. Across: millions of decisions seen." + (f" For scale, an earlier 15M-parameter model scores {old:.0f}% against 1800+ players." if old else ""),
                  [("1800+", 1, strong("1800+")), ("1600s–1700s", 2, strong("1600-1799")), ("Under 1600", 3, strong("under 1600"))])
    win = chart("How often it knows who will win", "From any point in the game. 50% is guessing.", [("Correct", 1, [(c["seen"] / 1e6, c["all"]["winner"]) for c in checks if "all" in c])])
    rows, rated = ladder(root)
    online = chart("Rating on the real ladder", "After each game, one line per version.", rated, "") + table(("Version", "Won", "Win rate", "Rating now", "Best"), rows, "No ladder games yet.")
    bots = lines(root / "opponents.jsonl")
    bot = table(("Version", "Opponent", "Teams", "Score", "Likely range", "Games"), [(b["model"], b["opponent"], b["teams"], f"{b['score']:.0f}%", f"{b['low']:.0f}–{b['high']:.0f}%", b["games"]) for b in bots[-24:]], "No games against bots yet.")
    rl = lines(root / "selfplay" / "metrics.jsonl")
    selfplay = table(("Games played", "Goal", "Variety of moves"), [(f"{rl[-1]['games']:,}", f"{SELFPLAY_GOAL:,}", f"{rl[-1]['entropy']:.2f} (healthy above 0.35)")] if rl else [], "Starts after imitation finishes.")
    money = one(root / "gpu-cost.json")
    spent = f"${money['hours'] * money['rate']:.2f} of the ${CAP:.0f} limit, {money['hours']:.1f} hours" if money else f"$0 of the ${CAP:.0f} limit. No GPU rented."
    raw = lines(root / "metrics.jsonl")[-8:]
    more = table(("Step", "Move loss", "Win loss", "Opponent loss", "Gradient", "Learning rate", "Decisions/s", "Time"), [tuple(r.get(k) for k in ("step", "policy", "value", "foe", "grad", "lr", "per_s", "time")) for r in raw], "Nothing logged yet.")
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width"><meta http-equiv=refresh content=30>
<title>{e(head)} · {done} · Pokémon bot</title><style>
:root{{color-scheme:light;--bg:#f6f6f5;--card:#fff;--ink:#191919;--soft:#666;--line:#e4e4e2;--s1:#257de0;--s2:#f47230;--s3:#00b894;--good:#008a17;--wait:#8a6100;--bad:#c62f30}}
@media(prefers-color-scheme:dark){{:root{{color-scheme:dark;--bg:#111;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#303030;--s1:#338ced;--s2:#e76624;--s3:#00a888;--good:#0aac23;--wait:#d28e05;--bad:#eb6263}}}}
*{{box-sizing:border-box}}body{{margin:0 auto;padding:24px 16px 60px;max-width:980px;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,system-ui,sans-serif}}
h1{{font-size:22px;margin:0}}h2{{font-size:17px;margin:34px 0 10px}}h3{{font-size:15px;margin:0}}.note,.empty,#fresh{{color:var(--soft);margin:2px 0 8px;font-size:13px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin-top:16px}}.tile,section,.box{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.tile b{{display:block;font-size:22px;margin:2px 0}}.tile p{{margin:0;font-size:13px;color:var(--soft)}}.tile i{{font-style:normal;font-size:16px}}.name{{font-size:13px;color:var(--soft)}}
.good i{{color:var(--good)}}.wait i{{color:var(--wait)}}.bad i{{color:var(--bad)}}.bad{{border-color:var(--bad)}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:12px}}@media(max-width:480px){{.two{{grid-template-columns:1fr}}}}svg{{width:100%;max-width:640px;height:auto}}
.grid{{stroke:var(--line)}}.tick,.end{{font-size:12px;fill:var(--soft)}}.end{{fill:var(--ink)}}.line{{fill:none;stroke-width:2}}.line.s1{{stroke:var(--s1)}}.line.s2{{stroke:var(--s2)}}.line.s3{{stroke:var(--s3)}}
.dot{{stroke:var(--card);stroke-width:2}}.dot.s1{{fill:var(--s1)}}.dot.s2{{fill:var(--s2)}}.dot.s3{{fill:var(--s3)}}.legend{{display:flex;gap:14px;font-size:12px;color:var(--soft)}}.key{{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px}}
.key.s1{{background:var(--s1)}}.key.s2{{background:var(--s2)}}.key.s3{{background:var(--s3)}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{text-align:left;padding:5px 10px 5px 0;border-bottom:1px solid var(--line)}}th{{color:var(--soft);font-weight:500}}
summary{{cursor:pointer;color:var(--soft);font-size:13px}}.box{{overflow-x:auto}}</style>
<h1>Pokémon bot, live progress</h1><p id=fresh>Updated {clock(now)}</p><div class=tiles>{top}</div>
<h2>Learning from people</h2><div class=two>{agree}{win}</div>
<h2>Online</h2>{online}
<h2>Against other bots</h2><div class=box>{bot}</div>
<h2>Self-play</h2><div class=box>{selfplay}</div>
<h2>Money</h2><div class=box>{e(spent)}</div>
<h2>What happens next</h2><div class=box>{e(notes.get('next', 'Nothing planned yet.'))}</div>
<h2>Details</h2><details class=box><summary>Raw training numbers</summary>{more}</details>
<script>const t={now * 1000:.0f};function f(){{const m=(Date.now()-t)/60000;if(m>3){{const p=document.getElementById('fresh');p.textContent='This page stopped updating '+Math.round(m)+' minutes ago, so what it says may be out of date.';p.style.color='var(--bad)'}}}}f();setInterval(f,5000)</script></html>"""


if __name__ == "__main__":
    root = Path(sys.argv[1])
    while True:
        try:
            tmp = root / "progress.tmp"
            tmp.write_text(page(root))
            tmp.replace(root / "progress.html")
        except Exception as error:                              # keep trying: the page itself warns when it is old
            print(time.strftime("%H:%M"), repr(error), flush=True)
            if "--once" in sys.argv:
                raise
        if "--once" in sys.argv:
            break
        time.sleep(EVERY)
