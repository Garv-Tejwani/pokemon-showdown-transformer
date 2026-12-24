"""Plays one live game at a time: server messages and requests in, commands out. It has no network client of its own."""
import re

import numpy as np
import torch

from showdown_transformer.training.batching import upload
from showdown_transformer.training.pool import KEYS, LeadValues, NeedValues, Seat
from showdown_transformer.policy import player
from showdown_transformer.lead import choose_lead

NAME = re.compile(r"^\|player\|p([12])\|[^|]+")


class BigPlayer:
    def __init__(self, path, greedy=True, max_slots=2, device="cpu"):
        if not greedy:
            raise ValueError("Live games always use the likeliest move")
        self.device = torch.device(device)
        self.net = player(path, self.device)
        self.games, self.sent, self.last_prediction, self.last_input = {}, {}, {}, None

    def think(self, seat, obs):
        cat, num = seat.turns.arrays()
        rows = len(obs["mask"]) if obs["mask"].ndim == 2 else 1
        batch = {k: obs[k] if obs["mask"].ndim == 2 else obs[k][None] for k in KEYS}
        count = 0 if obs["mask"].ndim == 2 else len(cat)            # nothing has happened when leads are chosen
        batch.update(turns_cat=cat, turns_num=num, turn_start=np.zeros(rows, np.int64), turn_count=np.full(rows, count))
        with torch.no_grad():
            logits, value = self.net.heads(upload(batch, self.device))
            return logits.float().softmax(-1).cpu().numpy(), self.net.value_scalar(value.float()).cpu().numpy()

    def lead(self, seat):
        kind = type(seat.encoder)
        try:
            return choose_lead(seat.view, LeadValues(kind))[0]
        except NeedValues as need:
            command, info = choose_lead(seat.view, LeadValues(kind, self.think(seat, need.args[0])[1]))
        if info["fallback"]:
            raise RuntimeError("No lead")
        return command

    def handle_request(self, room, side, request, events, corrected=False):
        key = room, side
        if key not in self.games:
            self.games[key] = Seat(f"live-{len(room)}", side)
        seat = self.games[key]
        # The view knows itself as Agent1 or Agent2. Ratings and avatars in these lines are not inputs.
        seat.logs.extend(NAME.sub(lambda m: f"|player|p{m[1]}|Agent{m[1]}", x) for x in events if not x.startswith("|error|"))
        seat.read()
        self.last_prediction = {}
        if not request or request.get("wait"):
            return None
        seat.view.parse_request(request)
        if request.get("teamPreview"):
            command = self.lead(seat).removeprefix("/")
        else:
            obs, choices = seat.position(request)
            refused = self.sent.get(key) if corrected else None
            if refused in choices.values() and len(choices) > 1:
                obs["mask"][[a for a, c in choices.items() if c == refused]] = False
            p, value = self.think(seat, obs)
            a = int(np.argmax(np.where(obs["mask"], p[0], -1.)))
            command, self.last_input = choices[a], obs
            self.last_prediction = dict(win_probability=float((value[0] + 1) / 2), probabilities=p[0].tolist())
        self.sent[key] = command
        return command

    def reconnect(self, room, side, events, request):
        """The server resends the whole public log, so start this game's record again from the beginning."""
        self.games.pop((room, side), None)
        return self.handle_request(room, side, request, events, corrected=bool(request.get("corrected")))

    def close_battle(self, room, side):
        self.games.pop((room, side), None)
        self.sent.pop((room, side), None)
