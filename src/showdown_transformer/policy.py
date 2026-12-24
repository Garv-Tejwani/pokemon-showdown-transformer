"""The full-size policy, 51.4M parameters: the whole-battle network with width 640 and 9 layers."""
from dataclasses import asdict
from pathlib import Path

import torch

from showdown_transformer import vocabulary
from showdown_transformer.model import MOVES, OPPONENT, TeamConfigV3, decision_tokens, masked
from showdown_transformer.observation import V3_MANIFEST
from showdown_transformer.history import WholeBattlePolicy

VERSION_BIG = 5
BIG = TeamConfigV3(width=640, layers=9, heads=10)
RATING = V3_MANIFEST["field_num"].index("rating_norm")          # then is_rated and is_tournament
PLAY_AS = ((1900 - 1400) / 700, 1., 0.)


class BigPolicy(WholeBattlePolicy):
    version = VERSION_BIG
    after = (2, 5, 8)
    play = False                    # in battle, always answer as a 1900 player would

    def __init__(self, config=None):
        super().__init__(config or BIG)
        torch.nn.init.normal_(self.names.weight, std=.5)            # 192-572 inputs feed each projection
        with torch.no_grad():
            self.names.weight[0] = 0.
        for lookup in self.lookups:                                 # new weights: let history contribute from the start
            torch.nn.init.normal_(lookup.out.weight, std=.02 / 9 ** .5)

    def encode_tokens(self, observation):
        if self.play:
            field = observation["field_num"].clone()
            field[:, RATING:RATING + 3] = field.new_tensor(PLAY_AS)
            observation = dict(observation, field_num=field)
        return super().encode_tokens(observation)

    def outputs(self, obs):
        """Everything training needs from one pass: masked logits, value logits, and the opponent's next action."""
        h = self.encode_tokens(obs)
        foe = h[:, OPPONENT]
        logits = masked(self.policy_logits(decision_tokens(h)), obs["mask"].bool(), prechecked=True)
        return logits, self.value_head(h[:, 0]), dict(
            opp_switch_logits=torch.cat((self.opp_stay_head(foe), self.opp_switch_head(h[:, OPPONENT + 1:MOVES]).squeeze(-1)), -1),
            opp_move_query=self.opp_move_query(foe), opp_tera_logit=self.opp_tera_head(foe).squeeze(-1))


def pack_model(model, **more):
    return dict(config=asdict(model.config), feature_version=VERSION_BIG, vocabulary=vocabulary.DIGEST,
                model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, **more)


def player(path, device="cpu"):
    """A checkpoint's averaged weights, ready to play."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = load_big(path, device, "mean" if "mean" in data else "model")[0].eval().requires_grad_(False)
    net.play = True
    return net


def load_big(path, device="cpu", part="model"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["feature_version"] != VERSION_BIG or data["vocabulary"] != vocabulary.DIGEST:
        raise ValueError(f"Not a checkpoint of this model: {Path(path)}")
    model = BigPolicy(TeamConfigV3(**data["config"]))
    model.load_state_dict(data[part])
    return model.to(device), data
