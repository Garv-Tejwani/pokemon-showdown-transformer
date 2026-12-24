"""What one player knows, as plain dictionaries, and the legal commands for the current request."""
from showdown_transformer.features import identifier, sorted_options
from showdown_transformer.observation import extract_v3_live_extras


def latest(collection):
    """The dataset records only the most recent condition, effect or field."""
    return next(reversed(collection), None)


def item_name(item):
    """poke-env uses "unknown_item" for hidden and an empty value for no item."""
    return "unknownitem" if item == "unknown_item" else item or "noitem"


def effect_name(pokemon):
    name = enum_name(latest(pokemon.effects), "noeffect")
    return "fallen" if name.startswith("fallen") else name  # The dataset omits the count.


def tera_name(pokemon):
    """poke-env exposes a Tera type only after use. Our own is in the server request."""
    if pokemon.tera_type is not None:
        return enum_name(pokemon.tera_type, "notype")
    return identifier((pokemon._last_request or {}).get("teraType") or "notype")


def enum_name(value, default):
    return identifier(value.name) if value is not None else default


def move_dict(move):
    return {"name": move.id, "move_type": enum_name(move.type, "notype"),
            "category": enum_name(move.category, "unknown"), "base_power": move.base_power,
            "accuracy": move.accuracy, "priority": move.priority,
            "current_pp": move.current_pp, "max_pp": move.max_pp}


def pokemon_dict(pokemon):
    if pokemon is None:
        return {}
    data = {"name": pokemon.species, "base_species": pokemon.base_species, "hp_pct": pokemon.current_hp_fraction,
            "types": " ".join(sorted(enum_name(t, "notype") for t in (pokemon.type_1, pokemon.type_2))),
            "item": item_name(pokemon.item), "ability": pokemon.ability or "unknownability",
            "lvl": pokemon.level, "status": enum_name(pokemon.status, "nostatus"),
            "effect": effect_name(pokemon),
            "tera_type": tera_name(pokemon),
            "is_terastallized": bool(getattr(pokemon, "is_terastallized", False)),
            "moves": [move_dict(move) for move in pokemon.moves.values()]}
    for stat, value in pokemon.base_stats.items():
        data["base_" + stat] = value
    for stat, value in pokemon.boosts.items():
        data[stat + "_boost"] = value
    return data


def fainted_opponents(view):
    """Every opponent publicly known to have fainted, under its team-preview name."""
    roster = {p.base_species for p in view.teampreview_opponent_team}
    return {p.species if p.species in roster else p.base_species if p.base_species in roster else p.species:
            pokemon_dict(p) for p in view.opponent_team.values() if p.fainted}


def state_from_battle(view, previous=None, request=None):
    previous = previous or {}
    candidates = [p for p in view.team.values()
                  if not p.active and (p.fainted if view.reviving else not p.fainted)]
    state = {"format": "gen9ou", "player_active_pokemon": pokemon_dict(view.active_pokemon),
             "opponent_active_pokemon": pokemon_dict(view.opponent_active_pokemon),
             "available_switches": [pokemon_dict(p) for p in candidates],
             "opponent_teampreview": [p.base_species for p in view.teampreview_opponent_team],
             "weather": enum_name(latest(view.weather), "noweather"),
             "battle_field": enum_name(latest(view.fields), "nofield"),
             "player_conditions": enum_name(latest(view.side_conditions), "noconditions"),
             "opponent_conditions": enum_name(latest(view.opponent_side_conditions), "noconditions"),
             "player_prev_move": previous.get(view.player_role, {}),
             "opponent_prev_move": previous.get(view.opponent_role, {}),
             "opponent_fainted": fainted_opponents(view),
             "opponents_remaining": 6 - sum(p.fainted for p in view.opponent_team.values()),
             "forced_switch": bool(view.force_switch), "can_tera": bool(view.can_tera),
             "battle_won": False, "battle_lost": False}
    state.update(extract_v3_live_extras(view, request=request))
    return state


def request_choices(view, state, request):
    """Map the 13 policy indices to legal commands for the current request."""
    moves, switches = sorted_options(state)
    choices = {}
    if not view.force_switch:
        active = request.get("active", [{}])[0]
        available = {identifier(move["id"]): i + 1
                     for i, move in enumerate(active.get("moves", [])) if not move.get("disabled")}
        for index, move in enumerate(moves):
            if move["name"] in available:
                order = "move " + str(available[move["name"]])
                choices[index] = order
                if active.get("canTerastallize"):
                    choices[index + 9] = order + " terastallize"
        if len(available) == 1 and not choices:
            # Struggle, recharging, or locked into a move called by Metronome or Copycat.
            choices[0] = "move " + str(next(iter(available.values())))
    allowed = {pokemon.species for pokemon in view.available_switches}
    team = request["side"]["pokemon"]
    for index, mon in enumerate(switches):
        if mon["name"] in allowed:
            pokemon = next(p for p in view.team.values() if p.species == mon["name"])
            slot = next(i + 1 for i, entry in enumerate(team) if entry["ident"] in view.team
                        and view.team[entry["ident"]] is pokemon)
            choices[index + 4] = "switch " + str(slot)
    if not choices:
        raise ValueError("No legal choices in local battle request")
    return choices
