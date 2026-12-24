"""The board transformer: 21 tokens in; a move, a win chance and the opponent's next action out."""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from showdown_transformer import vocabulary
from showdown_transformer.observation_base import MOVES, OPPONENT
from showdown_transformer.observation import EVENT_START_V3, SHAPES_V3, VERSION_V3, EncoderV3


def masked(logits, mask, *, prechecked=False):
    if not prechecked and not bool(mask.any(dim=-1).all()):
        raise ValueError("Policy received an observation with no valid action")
    return logits.float().masked_fill(~mask, -1e9)


def hl_gauss_support(bins=51, device=None):
    edges = torch.linspace(-1.0, 1.0, bins + 1, device=device)
    return 0.5 * (edges[:-1] + edges[1:])


def hl_gauss_targets(targets, bins=51, sigma=0.03):
    targets = targets.float().clamp(-1.0, 1.0)
    edges = torch.linspace(-1.0, 1.0, bins + 1, device=targets.device, dtype=targets.dtype)
    cdf = 0.5 * (1.0 + torch.erf((edges - targets.unsqueeze(-1)) / (math.sqrt(2.0) * sigma)))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def hl_gauss_expectation(logits, bins=51):
    probs = F.softmax(logits.float(), dim=-1)
    support = hl_gauss_support(bins, device=logits.device).to(probs.dtype)
    return (probs * support).sum(dim=-1)


def hl_gauss_loss(logits, targets, bins=51, sigma=0.03):
    target_probs = hl_gauss_targets(targets, bins=bins, sigma=sigma)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    return -(target_probs * log_probs).sum(dim=-1).mean()


@dataclass
class TeamConfigV3:
    width: int = 384
    embedding: int = 64
    layers: int = 8
    heads: int = 6
    value_bins: int = 51
    value_sigma: float = 0.03
    adapter_width: int = 0


def decision_tokens(hidden):
    """Field, four moves and five switches. Bench and move order match the action mask."""
    return torch.cat((hidden[:, :1], hidden[:, MOVES:EVENT_START_V3], hidden[:, 2:7]), dim=1)


class ActionScores(nn.Module):
    """Share parameters over moves and over bench slots, including separate Tera scores."""
    def __init__(self, width, inner):
        super().__init__()
        self.context = nn.Linear(width, inner)
        self.choice = nn.Linear(width, inner)
        self.output = nn.Sequential(nn.LeakyReLU(), nn.Linear(inner, inner), nn.LeakyReLU(),
                                    nn.Linear(inner, 3))

    def forward(self, tokens):
        scores = self.output(self.context(tokens[:, :1]) + self.choice(tokens[:, 1:]))
        return torch.cat((scores[:, :4, 0], scores[:, 4:, 1], scores[:, :4, 2]), dim=-1)


class TeamPolicyV3(nn.Module):
    """Version 3. 8x384 transformer with R1-R6 inputs, HL-Gauss value head, and D1 opponent-action head."""

    version = VERSION_V3
    encoder_factory = EncoderV3

    def __init__(self, config=None):
        super().__init__()
        self.config = config or TeamConfigV3()
        c = self.config
        sizes = {name: shape[-1] for name, (shape, _) in SHAPES_V3.items()}
        self.names = nn.Embedding(len(vocabulary.NAMES), c.embedding, padding_idx=0)
        self.field = nn.Linear(sizes["field_cat"] * c.embedding + sizes["field_num"], c.width)
        self.moves = nn.Linear(sizes["move_cat"] * c.embedding + sizes["move_num"], c.width)
        # One shared transformation per known move, summed, so move order cannot matter.
        self.known_move = nn.Linear(c.embedding + 1, c.width)
        self.pokemon = nn.Linear(sizes["mon_cat"] * c.embedding + sizes["mon_num"], c.width)
        self.event = nn.Linear(sizes["event_cat"] * c.embedding + sizes["event_num"], c.width)
        self.roles = nn.Embedding(7, c.width)
        # field, own active, own switches, opposing active, opposing bench, moves, recent events
        self.register_buffer(
            "role_ids",
            torch.tensor([0, 1, *[2] * 5, 3, *[4] * 5, *[5] * 4, *[6] * 4]),
            persistent=False,
        )
        layer = nn.TransformerEncoderLayer(c.width, c.heads, 4 * c.width, dropout=0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, c.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(c.width)
        self.move_head = nn.Linear(c.width, 2)
        self.switch_head = nn.Linear(c.width, 1)
        self.value_head = nn.Sequential(
            nn.Linear(c.width, c.width),
            nn.GELU(),
            nn.Linear(c.width, c.value_bins),
        )
        # D1 opponent-action head: stay vs 5 bench switches, move query against vocabulary, Tera logit.
        self.opp_switch_head = nn.Linear(c.width, 1)
        self.opp_move_query = nn.Linear(c.width, c.embedding)
        self.opp_tera_head = nn.Linear(c.width, 1)
        self.opp_stay_head = nn.Linear(c.width, 1)
        self.adapter = ActionScores(c.width, c.adapter_width) if c.adapter_width else None
        if self.adapter is not None:
            nn.init.zeros_(self.adapter.output[-1].weight)
            nn.init.zeros_(self.adapter.output[-1].bias)

    def value_scalar(self, value_out):
        return hl_gauss_expectation(value_out, self.config.value_bins)

    def value_loss(self, value_out, targets):
        return hl_gauss_loss(value_out, targets, self.config.value_bins, self.config.value_sigma)

    def encode_tokens(self, observation):
        def join(kind):
            names = self.names(observation[kind + "_cat"].long()).flatten(-2)
            return torch.cat((names, observation[kind + "_num"].float()), dim=-1)

        known = observation["mon_moves"].long()
        left = observation["mon_num"][..., 17:21].float().unsqueeze(-1)  # PP fraction of those moves
        sets = self.known_move(torch.cat((self.names(known), left), dim=-1))
        sets = (sets * (known > 0).unsqueeze(-1)).sum(dim=-2)
        tokens = torch.cat((
            self.field(join("field")).unsqueeze(1),
            self.pokemon(join("mon")) + sets,
            self.moves(join("move")),
            self.event(join("event")),
        ), dim=1) + self.roles(self.role_ids)
        return self.norm(self.encoder(tokens, src_key_padding_mask=~observation["present"].bool()))

    def policy_logits(self, decisions):
        moves = self.move_head(decisions[:, 1:5])
        switches = self.switch_head(decisions[:, 5:]).squeeze(-1)
        logits = torch.cat((moves[:, :, 0], switches, moves[:, :, 1]), dim=-1)
        if self.adapter is not None:
            logits = logits + self.adapter(decisions)
        return logits

    def forward(self, observation, return_aux=False, *, mask_prechecked=False):
        hidden = self.encode_tokens(observation)
        logits = self.policy_logits(decision_tokens(hidden))
        masked_logits = masked(logits, observation["mask"].bool(), prechecked=mask_prechecked)
        value_out = self.value_head(hidden[:, 0])
        if not return_aux:
            return masked_logits, value_out
        opp_active = hidden[:, OPPONENT]
        opp_stay = self.opp_stay_head(opp_active)
        opp_switches = self.opp_switch_head(hidden[:, OPPONENT + 1:MOVES]).squeeze(-1)
        aux = {
            "opp_switch_logits": torch.cat((opp_stay, opp_switches), dim=-1),
            "opp_move_query": self.opp_move_query(opp_active),
            "opp_tera_logit": self.opp_tera_head(opp_active).squeeze(-1),
        }
        return masked_logits, value_out, aux

    def predict_opponent_action(self, observation, candidate_move_ids=None):
        _, _, aux = self.forward(observation, return_aux=True)
        return self.opponent_from_aux(observation, aux, candidate_move_ids)

    def opponent_from_aux(self, observation, aux, candidate_move_ids=None):
        """Score a sampled moveset using a shared public-position encoding."""
        switch_logits = aux["opp_switch_logits"].float()
        opp_bench_present = observation["present"][:, OPPONENT + 1:MOVES].bool()
        switch_mask = torch.cat((torch.ones_like(opp_bench_present[:, :1]), opp_bench_present), dim=-1)
        switch_probs_all = F.softmax(switch_logits.masked_fill(~switch_mask, -1e9), dim=-1)
        result = {
            "stay_prob": switch_probs_all[:, 0],
            "switch_probs": switch_probs_all[:, 1:],
            "tera_prob": torch.sigmoid(aux["opp_tera_logit"].float()),
        }
        if candidate_move_ids is not None:
            query = aux["opp_move_query"].float()
            cand = torch.as_tensor(candidate_move_ids, dtype=torch.long, device=query.device)
            emb = self.names(cand).float()
            scale = math.sqrt(self.config.embedding)
            if cand.ndim == 1:
                result["move_scores"] = torch.matmul(query, emb.transpose(0, 1)) / scale
            else:
                result["move_scores"] = torch.einsum("be,bme->bm", query, emb) / scale
        return result


def tensor_batch(observations, device):
    import numpy as np
    return {key: torch.as_tensor(np.stack([obs[key] for obs in observations]), device=device)
            for key in observations[0]}
