"""A network with a view of every past turn.

`TurnLog` turns one player's battle log into one short record per finished turn. `WholeBattlePolicy` is the
version 3 network plus a few small lookups, which let each board token search those records. The lookups start
with no effect, so a freshly converted model plays exactly like the network it came from.
"""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from showdown_transformer import vocabulary
from showdown_transformer.features import identifier
from showdown_transformer.model import TeamConfigV3, TeamPolicyV3, decision_tokens, masked
from showdown_transformer.vocabulary import index

VERSION_WHOLE = 4
TURN_CAT, TURN_NUM = 8, 16
AFTER = (2, 4, 6)          # a lookup follows each of these layers
AGES = 16                  # how long ago a turn was, in steps that widen with age


def health(text):
    """'150/300 par' -> .5, '0 fnt' -> 0."""
    text = text.split(" ")[0]
    if "/" in text:
        a, b = text.split("/")
        return float(a) / float(b)
    return 0. if text in ("0", "0.0") else 1.


class TurnLog:
    """One player's record of the battle, from the lines that player was sent."""

    def __init__(self, seat):
        self.seat = seat
        self.cat, self.num = [], []
        self.species, self.hp = ["", ""], [1., 1.]
        self.turn = 0
        self._start()

    def __len__(self):
        return len(self.cat)

    def _start(self):
        self.begin = (list(self.species), list(self.hp))
        self.act, self.tera = [None, None], ["", ""]
        self.fainted, self.stopped, self.first = [0., 0.], [0., 0.], None

    def _acted(self, side, kind, value):
        if self.act[side] is None and not self.fainted[side]:
            self.act[side] = (kind, value)
            if self.first is None:
                self.first = side

    def feed(self, line):
        p = line.split("|")
        if len(p) < 3 or p[0]:
            return
        kind = p[1]
        if kind == "turn":
            if self.turn:
                self._finish()
            self.turn = int(p[2])
            self._start()
            return
        if p[2][:2] not in ("p1", "p2") or len(p) < 4 and kind != "faint":
            return
        side = int(p[2][1]) - 1 ^ self.seat                         # 0 is this player
        if kind in ("switch", "drag", "replace"):
            name = identifier(p[3].split(",")[0])
            if kind == "switch":
                self._acted(side, "species", name)
            self.species[side] = name
            if len(p) > 4 and p[4]:
                self.hp[side] = health(p[4])
        elif kind in ("detailschange", "-formechange"):
            self.species[side] = identifier(p[3].split(",")[0])
        elif kind == "move":
            self._acted(side, "move", identifier(p[3]))
        elif kind == "cant":
            self.stopped[side] = 1.
        elif kind == "-terastallize":
            self.tera[side] = identifier(p[3])
        elif kind in ("-damage", "-heal", "-sethp"):
            if p[2][2:3] in "ab":                                   # someone on the field
                self.hp[side] = health(p[3])
        elif kind == "faint":
            self.fainted[side] = 1.
            self.hp[side] = 0.

    def _finish(self):
        (was, hp), row = self.begin, []
        for s in (0, 1):
            row += [index("species", was[s]), index(*self.act[s]) if self.act[s] else 0]
        row += [index("type", t) for t in self.tera] + [index("species", n) for n in self.species]
        switched = [float(bool(a) and a[0] == "species") for a in self.act]
        self.cat.append(row)
        self.num.append([1., min(self.turn / 60., 2.), *switched, *[float(a is None) for a in self.act], *hp, *self.hp,
                         *self.fainted, *self.stopped, float(self.first == 0), float(self.first == 1)])

    def arrays(self):
        return (np.array(self.cat, np.int16).reshape(-1, TURN_CAT), np.array(self.num, np.float32).reshape(-1, TURN_NUM))


class Lookup(nn.Module):
    """Board tokens search the past turns. Its last layer starts at zero, so at first it adds nothing."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.ask, self.turns = nn.LayerNorm(width), nn.LayerNorm(width)
        self.q, self.kv = nn.Linear(width, width), nn.Linear(width, 2 * width)
        self.out = nn.Linear(width, width)
        self.age = nn.Parameter(torch.zeros(heads, AGES + 1))       # the last column belongs to "nothing useful"
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, rows, where, ages, blocked, far=None):
        kv = self.kv(self.turns(rows))
        found = self.search(x, kv, where, ages, blocked)
        if far is not None:                                         # the few rows whose history is longer than the common window
            which, *window = far
            found = found.index_copy(0, which, self.search(x[which], kv, *window).to(found.dtype))
        return x + self.out(found)

    def search(self, x, kv, where, ages, blocked):
        b, n, w = x.shape                                           # each turn is prepared once, however many rows look at it

        def split(v):
            return v.view(b, -1, self.heads, w // self.heads).transpose(1, 2)
        k, v = kv[where].chunk(2, -1)
        bias = self.age[:, ages].transpose(0, 1).masked_fill(blocked[:, None], float("-inf"))
        found = F.scaled_dot_product_attention(split(self.q(self.ask(x))), split(k), split(v), attn_mask=bias[:, :, None].expand(-1, -1, n, -1))
        return found.transpose(1, 2).reshape(b, n, w)


class WholeBattlePolicy(TeamPolicyV3):
    """Expects the version 3 observation plus: turns_cat and turns_num, the records of all battles in the batch
    one after another, and turn_start and turn_count, where each row's own battle begins and how much of it was over."""

    version = VERSION_WHOLE
    after = AFTER

    def __init__(self, config=None):
        super().__init__(config)
        c = self.config
        self.turn_in = nn.Linear(TURN_CAT * c.embedding + TURN_NUM, c.width)
        self.nothing = nn.Parameter(torch.zeros(1, c.width))
        self.lookups = nn.ModuleList(Lookup(c.width, c.heads) for _ in self.after)

    def recall(self, obs):
        cat = self.names(obs["turns_cat"].long()).flatten(-2)
        rows = torch.cat((self.nothing, self.turn_in(torch.cat((cat, obs["turns_num"].float()), -1))))
        start, count = obs["turn_start"].long(), obs["turn_count"].long()
        longest = int(obs["turn_longest"]) if "turn_longest" in obs else int(count.max())
        if "turn_far" not in obs:
            return (rows, *self.window(start, count, longest))
        which = obs["turn_far"]                                     # rows with more turns than obs["turn_near"]
        far = (which, *self.window(start[which], count[which], longest)) if len(which) else None
        return (rows, *self.window(start, count, obs["turn_near"]), far)

    @staticmethod
    def window(start, count, longest):
        ago = torch.arange(longest, device=start.device)[None]      # 0 is the turn that just ended
        ok = ago < count[:, None]
        where = torch.where(ok, start[:, None] + count[:, None] - ago, 0)   # row 0 is `nothing`, so turns begin at 1
        ages = (2 * torch.log2(ago.float() + 1)).long().clamp(max=AGES - 1).expand_as(where)
        one = torch.ones_like(start)[:, None]
        return (torch.cat((0 * one, where), 1), torch.cat((AGES * one, ages), 1), torch.cat((one < 0, ~ok), 1))

    def encode_tokens(self, observation):
        def join(kind):
            names = self.names(observation[kind + "_cat"].long()).flatten(-2)
            return torch.cat((names, observation[kind + "_num"].float()), dim=-1)

        known = observation["mon_moves"].long()
        left = observation["mon_num"][..., 17:21].float().unsqueeze(-1)
        sets = self.known_move(torch.cat((self.names(known), left), dim=-1))
        sets = (sets * (known > 0).unsqueeze(-1)).sum(dim=-2)
        x = torch.cat((self.field(join("field")).unsqueeze(1), self.pokemon(join("mon")) + sets,
                       self.moves(join("move")), self.event(join("event"))), dim=1) + self.roles(self.role_ids)
        hide = torch.zeros(x.shape[:2], device=x.device).masked_fill(~observation["present"].bool(), float("-inf"))
        past = self.recall(observation) if "turns_cat" in observation else None
        for i, layer in enumerate(self.encoder.layers, 1):
            x = layer(x, src_key_padding_mask=hide)
            if past is not None and i in self.after:
                x = self.lookups[self.after.index(i)](x, *past)
        return self.norm(x)

    def heads(self, observation, value_grad=1.):
        """Masked logits and value logits. `value_grad` scales how strongly value learning may change the shared layers."""
        hidden = self.encode_tokens(observation)
        first = hidden[:, 0]
        if value_grad != 1.:
            first = value_grad * first + (1 - value_grad) * first.detach()
        return masked(self.policy_logits(decision_tokens(hidden)), observation["mask"].bool(), prechecked=True), self.value_head(first)


def convert(path, device="cpu"):
    """A whole-battle model that plays like the version 3 checkpoint at `path`."""
    old = torch.load(path, map_location="cpu", weights_only=True)
    if old["feature_version"] != 3 or old["vocabulary"] != vocabulary.DIGEST:
        raise ValueError("Not a matching version 3 checkpoint")
    torch.manual_seed(15)
    model = WholeBattlePolicy(TeamConfigV3(**old["config"]))
    missing, extra = model.load_state_dict(old["model"], strict=False)
    if extra or any(not k.startswith(("turn_in.", "nothing", "lookups.")) for k in missing):
        raise ValueError(f"Unexpected parameters: {missing} {extra}")
    return model.to(device)


def load_whole(path, device="cpu"):
    data = torch.load(path, map_location=device, weights_only=True)
    if data["feature_version"] != VERSION_WHOLE or data["vocabulary"] != vocabulary.DIGEST:
        raise ValueError(f"Not a whole-battle checkpoint: {Path(path)}")
    model = WholeBattlePolicy(TeamConfigV3(**data["config"])).to(device)
    model.load_state_dict(data["model"])
    return model, data
