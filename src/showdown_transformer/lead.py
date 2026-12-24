"""Choose the opening lead: value all 36 lead pairings with the network, then solve that small game."""

import json
import random
import time

import numpy as np
import torch

from showdown_transformer.model import tensor_batch
from showdown_transformer.observation_base import Encoder
from showdown_transformer.observation import extract_v3_live_extras
from showdown_transformer.battle_state import pokemon_dict
from showdown_transformer.matrix_game import solve_matrix_game


def _value_scalar(model, val_out):
    """Map raw model value output to scalar win-value in [-1, 1] for both V2 and V3."""
    if hasattr(model, "value_scalar"):
        return model.value_scalar(val_out)
    return val_out.tanh()


@torch.no_grad()
def choose_lead(battle, model, device="cpu", greedy=True, rng=None, regret_iters=300, *, frozen_cache=None):
    """Evaluate all N_our x N_opp lead matchups with the model's value head and solve the Nash lead game.

    Returns:
        (order_command, diagnostics_dict) where order_command is e.g. '/team 312456'.
    """
    t0 = time.perf_counter()
    our_mons = list(battle.team.values())
    opp_mons = list(getattr(battle, "teampreview_opponent_team", None) or battle.opponent_team.values())
    n_our = len(our_mons)
    n_opp = len(opp_mons)
    if n_our == 0:
        return "/team 123456", {"chosen_slot": 1, "elapsed_ms": 0.0, "fallback": True}
    if n_our == 1 or n_opp == 0:
        order = "".join(str(i) for i in range(1, n_our + 1))
        return f"/team {order}", {"chosen_slot": 1, "elapsed_ms": 0.0, "fallback": False}

    our_dicts = [pokemon_dict(p) for p in our_mons]
    opp_dicts = [pokemon_dict(p) for p in opp_mons]
    opp_preview = [getattr(p, "base_species", None) or p.species for p in opp_mons]
    encoder_cls = getattr(model, "encoder_factory", Encoder)
    v3_extras = extract_v3_live_extras(battle) if hasattr(battle, "side_conditions") else {}
    if v3_extras:
        v3_extras = {**v3_extras, "v3_own_vol": 0, "v3_opp_vol": 0, "v3_turn": 1}

    key = None
    if frozen_cache is not None and greedy and not model.training:
        # Preserve order, exact own stats and all opponent-visible preview
        # inputs. No games, hidden opponent sets or battle objects are cached.
        key = json.dumps((our_dicts, opp_dicts, opp_preview, v3_extras, regret_iters),
                         separators=(",", ":"))
        if key in frozen_cache:
            command, info = frozen_cache[key]
            frozen_cache.move_to_end(key)
            return command, {**info, "elapsed_ms": round((time.perf_counter()-t0)*1000, 2)}

    observations = []
    for i in range(n_our):
        switches = [our_dicts[k] for k in range(n_our) if k != i]
        for j in range(n_opp):
            state = {
                "format": "gen9ou",
                "player_active_pokemon": our_dicts[i],
                "opponent_active_pokemon": opp_dicts[j],
                "available_switches": switches,
                "opponent_teampreview": opp_preview,
                "weather": "noweather",
                "battle_field": "nofield",
                "player_conditions": "noconditions",
                "opponent_conditions": "noconditions",
                "player_prev_move": {},
                "opponent_prev_move": {},
                "opponent_fainted": {},
                "opponents_remaining": n_opp,
                "forced_switch": False,
                "can_tera": True,
                "battle_won": False,
                "battle_lost": False,
                **v3_extras,
            }
            observations.append(encoder_cls().encode(state))

    _, values = model(tensor_batch(observations, device))
    payoff = _value_scalar(model, values).detach().float().cpu().numpy().astype(np.float64).reshape(n_our, n_opp)

    eq_p, eq_q, game_value = solve_matrix_game(payoff, iters=regret_iters)
    lead_evs = payoff @ eq_q

    if greedy:
        best_p = float(eq_p.max())
        tied = [idx for idx, pr in enumerate(eq_p) if pr >= best_p - 1e-4]
        chosen_idx = max(tied, key=lambda idx: (float(lead_evs[idx]), float(payoff[idx].mean())))
    else:
        gen = rng or random.Random()
        cleaned = np.where(eq_p >= 1e-3, eq_p, 0.0)
        total = float(cleaned.sum())
        weights = (cleaned / total).tolist() if total > 0 else eq_p.tolist()
        chosen_idx = gen.choices(range(n_our), weights=weights, k=1)[0]

    slot = chosen_idx + 1
    order = [slot] + [k for k in range(1, n_our + 1) if k != slot]
    cmd = "/team " + "".join(str(k) for k in order)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    diagnostics = {
        "chosen_slot": slot,
        "chosen_species": our_dicts[chosen_idx]["name"],
        "game_value": float(game_value),
        "eq_probs": {our_dicts[i]["name"]: round(float(eq_p[i]), 4) for i in range(n_our)},
        "lead_evs": {our_dicts[i]["name"]: round(float(lead_evs[i]), 4) for i in range(n_our)},
        "elapsed_ms": round(elapsed_ms, 2),
        "fallback": False,
    }
    if key is not None:
        frozen_cache[key] = cmd, diagnostics
        if len(frozen_cache) > 512:
            frozen_cache.popitem(last=False)
    return cmd, diagnostics
