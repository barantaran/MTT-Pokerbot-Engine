"""Bet-or-check by EV: value bets pay when worse hands call, bluffs when ranges fold."""

import pytest
from treys import Card

from engine.postflop_ev import BettingConfig, aggressor_behind, choose_bet, continue_share

CONFIG = BettingConfig()


def _profile(continue_vs_bet, faced=500):
    return {"continue_vs_bet": continue_vs_bet, "faced_bets": faced}


def test_bigger_bets_get_fewer_calls_and_small_samples_stay_typical():
    profile = _profile(0.6)
    assert continue_share(profile, 0.33, CONFIG) > continue_share(profile, 0.66, CONFIG) > continue_share(profile, 1.0, CONFIG)
    assert continue_share(None, CONFIG.reference_size, CONFIG) == pytest.approx(CONFIG.typical_continue)
    few = continue_share(_profile(1.0, faced=4), CONFIG.reference_size, CONFIG)
    assert CONFIG.typical_continue < few < CONFIG.typical_continue + 0.05
    assert continue_share(_profile(1.0), 1.0, CONFIG) > 0.95  # a station calls any size
    assert continue_share(_profile(1.0, faced=100000), 2.0, CONFIG) == pytest.approx(1.0, abs=1e-3)


def _choose(equity_by_keep, profile, pot=1000, stack=10000, leading=False):
    return choose_bet(
        leading=leading,
        pot=pot,
        max_bet=stack,
        min_bet=100,
        current_keeps={"v": 1.0},
        profiles={"v": profile},
        equity=lambda keeps: equity_by_keep(keeps[0]),
        config=CONFIG,
    )


def test_air_bluffs_a_folder_but_never_a_calling_station():
    air = lambda keep: 0.10 * keep  # air loses more the stronger the continuing range
    assert _choose(air, _profile(0.25)).amount > 0
    assert _choose(air, _profile(1.0)).amount == 0


def test_the_nuts_bets_big_into_a_station():
    nuts = lambda keep: 0.98
    choice = _choose(nuts, _profile(1.0))
    assert choice.size == pytest.approx(1.0)


def test_a_bluff_catcher_checks_against_a_station_but_bets_a_folder():
    # Beats the bottom of the range, loses to whatever continues.
    catcher = lambda keep: 0.55 if keep >= 0.99 else 0.15
    assert _choose(catcher, _profile(0.95)).amount == 0
    assert _choose(catcher, _profile(0.30)).amount > 0  # folds enough: it becomes a bluff


def test_bet_amount_respects_stack_and_min_bet():
    choice = _choose(lambda keep: 0.98, _profile(1.0), pot=1000, stack=400)
    assert choice.amount == 400
    small_pot = _choose(lambda keep: 0.98, _profile(1.0), pot=150)
    assert small_pot.amount >= 100


def _bot_state(hole, board, *, villain_continue):
    events = [
        {"type": "hand_start", "players": [{"name": "hero"}, {"name": "v"}]},
        {"type": "action", "player": "v", "action": "check", "street": "flop", "amount": 0, "call_amount": 0},
    ]
    return {
        "hole_cards": [Card.new(card) for card in hole],
        "board_cards": [Card.new(card) for card in board],
        "_hand_events": events,
        "pot_size": 600,
        "stack_size": 9700,
        "call_amount": 0,
        "min_raise": 100,
        "blinds": {"small": 50, "big": 100},
        "active_players": 2,
        "player_id": "hero",
        "position": "BTN",
        "preflop_spot_type": "srp",
        "game": "cash",
        "postflop_stats": {"v": _profile(villain_continue)},
    }


def test_bot_value_bets_a_set_and_records_the_ev_options():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    bot = ConfiguredTournamentEquityBot(postflop_betting=True)
    state = _bot_state(["7s", "7d"], ["7h", "Kc", "2d"], villain_continue=0.9)
    action, amount = bot.get_action(state)
    assert action == "raise" and 100 <= amount <= 9700
    assert state["_bot_tool_event"]["tool"] == "postflop_ev"
    assert "check" in state["_bot_tool_event"]["options"]


def test_bot_without_ev_betting_keeps_the_threshold_rule():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    state = _bot_state(["7s", "7d"], ["7h", "Kc", "2d"], villain_continue=0.9)
    ConfiguredTournamentEquityBot().get_action(state)
    assert state.get("_bot_tool_event", {}).get("tool") != "postflop_ev"


def test_config_rejects_unknown_keys():
    assert BettingConfig.from_mapping(None) is None
    assert BettingConfig.from_mapping({"enabled": False}) is None
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"size": [0.5]})


def _act(player, action, street):
    return {"type": "action", "player": player, "action": action, "street": street}


def test_aggressor_behind_marks_leads_into_the_last_raiser():
    start = {"type": "hand_start", "players": [{"name": "hero"}, {"name": "v"}]}
    called = [start, _act("v", "raise", "preflop"), _act("hero", "call", "preflop")]
    assert aggressor_behind(called, "hero", "flop")  # hero acts first: a donk lead
    assert not aggressor_behind(called + [_act("v", "check", "flop")], "hero", "flop")  # checked to: a stab
    raised = [start, _act("hero", "raise", "preflop"), _act("v", "call", "preflop")]
    assert not aggressor_behind(raised, "hero", "flop")  # hero's own c-bet
    flop_bet = called + [_act("v", "raise", "flop"), _act("hero", "call", "flop")]
    assert aggressor_behind(flop_bet, "hero", "turn")  # leading the turn into the flop bettor
    assert not aggressor_behind(called + [_act("v", "check", "flop"), _act("hero", "check", "flop")], "hero", "turn")


def test_leads_into_the_aggressor_need_a_near_nut_hand():
    medium = lambda keep: 0.62
    assert _choose(medium, _profile(0.9)).amount > 0
    lead = _choose(medium, _profile(0.9), leading=True)
    assert lead.amount == 0 and "lead" in lead.options
    assert _choose(lambda keep: 0.95, _profile(0.9), leading=True).amount > 0


def test_pot_sized_bets_are_kept_for_strong_hands():
    air = lambda keep: 0.10 * keep
    assert _choose(air, _profile(0.1)).size < CONFIG.big_size  # bluffs a folder, but smaller
    assert _choose(lambda keep: 0.98, _profile(1.0)).size >= CONFIG.big_size
    medium = lambda keep: 0.62
    assert _choose(medium, _profile(0.6)).size < CONFIG.big_size
    assert _choose(medium, _profile(1.0)).size >= CONFIG.big_size  # a known station pays a medium hand off


def _river_call_state(call_amount):
    state = _bot_state(["Qs", "Qd"], ["7h", "Kc", "2d", "4s", "9c"], villain_continue=0.6)
    state["_hand_events"][-1] = {
        "type": "action", "player": "v", "action": "raise", "street": "river",
        "amount": call_amount, "call_amount": 0, "pot_size": 600,
    }
    state["call_amount"] = call_amount
    state["pot_size"] = 600 + call_amount
    state["preflop_spot_type"] = "three_bet"
    return state


def test_river_call_margin_zero_calls_closer_to_the_price():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    default = ConfiguredTournamentEquityBot()
    priced = ConfiguredTournamentEquityBot(river_call_margin=0.0)
    kwargs = dict(street=5, active_players=2, stack_bb=50, game_state={}, spot_type="three_bet", position="BB")
    assert default._call_margin(**kwargs) > 0.05  # river base plus 3-bet pot tightness
    assert priced._call_margin(**kwargs) == 0.0
    assert priced._call_margin(**dict(kwargs, street=4)) == default._call_margin(**dict(kwargs, street=4))


def test_turn_call_margin_replaces_the_turn_margin_only():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    default = ConfiguredTournamentEquityBot()
    priced = ConfiguredTournamentEquityBot(turn_call_margin=-0.02)
    kwargs = dict(street=4, active_players=2, stack_bb=50, game_state={}, spot_type="three_bet", position="BB")
    assert default._call_margin(**kwargs) > 0.04
    assert priced._call_margin(**kwargs) == -0.02
    for street in (3, 5):
        assert priced._call_margin(**dict(kwargs, street=street)) == default._call_margin(**dict(kwargs, street=street))


def test_flop_call_margin_replaces_the_flop_margin_only():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    default = ConfiguredTournamentEquityBot()
    priced = ConfiguredTournamentEquityBot(flop_call_margin=-0.02)
    kwargs = dict(street=3, active_players=2, stack_bb=50, game_state={}, spot_type="srp", position="BB")
    assert default._call_margin(**kwargs) > 0.03
    assert priced._call_margin(**kwargs) == -0.02
    assert priced._call_margin(**dict(kwargs, active_players=3)) == pytest.approx(-0.008)
    for street in (4, 5):
        assert priced._call_margin(**dict(kwargs, street=street)) == default._call_margin(**dict(kwargs, street=street))


def _flop_bet_state(raises):
    state = _bot_state(["6h", "5h"], ["Kh", "9h", "2c"], villain_continue=0.6)
    state["_hand_events"][-1] = {
        "type": "action", "player": "v", "action": "raise", "street": "flop",
        "amount": 300, "call_amount": 0, "pot_size": 600,
    }
    for _ in range(raises - 1):
        state["_hand_events"].append(dict(state["_hand_events"][-1]))
    state["call_amount"] = 300
    state["pot_size"] = 900
    return state


def test_flop_bluff_raise_raises_draws_against_the_first_bet_only():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    always = {"min_equity": 0.0, "max_equity": 0.6, "rate": 1.0}
    state = _flop_bet_state(1)
    assert ConfiguredTournamentEquityBot(flop_bluff_raise=always).get_action(state)[0] == "raise"
    assert any(t["tool"] == "flop_bluff_raise" for t in state["_bot_tool_events"])
    assert ConfiguredTournamentEquityBot(flop_bluff_raise=dict(always, rate=0.0)).get_action(_flop_bet_state(1))[0] != "raise"
    assert ConfiguredTournamentEquityBot(flop_bluff_raise=always).get_action(_flop_bet_state(2))[0] != "raise"


def test_flop_raise_threshold_add_moves_the_flop_value_raise_threshold():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    state = _bot_state(["Ks", "Kd"], ["Kh", "9h", "2c"], villain_continue=0.6)  # a set: raises either way
    state["_hand_events"][-1] = {"type": "action", "player": "v", "action": "raise", "street": "flop", "amount": 300, "call_amount": 0, "pot_size": 600}
    state.update(call_amount=300, pot_size=900)
    assert ConfiguredTournamentEquityBot(flop_raise_threshold_add=0.05).get_action(state)[0] == "raise"
    assert ConfiguredTournamentEquityBot(flop_raise_threshold_add=0.5).get_action(dict(state))[0] != "raise"


def test_close_spots_are_estimated_again_with_more_runs(monkeypatch):
    import players.tournament_equity_bot as module

    calls = []
    real = module.estimate_equity

    def spy(**kwargs):
        calls.append(kwargs.get("iterations"))
        return real(**kwargs)

    monkeypatch.setattr(module, "estimate_equity", spy)
    bot = module.ConfiguredTournamentEquityBot(close_spot_iterations=600, river_call_margin=0.0)
    bot.close_spot_band = 1.0  # every call counts as close
    bot.get_action(_river_call_state(400))
    assert calls[0] is None and calls[-1] == 600
    calls.clear()
    module.ConfiguredTournamentEquityBot().get_action(_river_call_state(400))
    assert 600 not in calls


def test_near_equal_options_are_mixed_and_clear_ones_are_not():
    import random

    mixed = BettingConfig(mix_band_pot=1.0)
    narrow = BettingConfig(mix_band_pot=0.02)

    def pick(equity_fn, profile, config, seed):
        return choose_bet(
            pot=1000, max_bet=10000, min_bet=100, current_keeps={"v": 1.0}, profiles={"v": profile},
            equity=lambda keeps: equity_fn(keeps[0]), config=config, rng=random.Random(seed),
        ).size

    close = lambda keep: 0.5  # betting and checking are worth about the same
    sizes = {pick(close, _profile(0.6), mixed, seed) for seed in range(40)}
    assert len(sizes) > 1 and 0.0 in sizes
    assert {pick(close, _profile(0.6), CONFIG, seed) for seed in range(40)} == {pick(close, _profile(0.6), CONFIG, 0)}
    nuts = {pick(lambda keep: 0.98, _profile(1.0), narrow, seed) for seed in range(40)}
    assert 0.0 not in nuts  # never slowplays a clear value bet


def test_close_calls_are_mixed_and_reproducible():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    bot = ConfiguredTournamentEquityBot(call_mix_band=1.0, river_call_margin=0.0)
    actions = []
    for pot in range(600, 1400, 20):
        state = _river_call_state(400)
        state["pot_size"] = pot
        actions.append(bot.get_action(dict(state))[0])
    assert "fold" in actions and len(set(actions)) > 1
    state = _river_call_state(400)
    assert bot.get_action(dict(state)) == bot.get_action(dict(state))


def test_a_committed_call_drops_the_margin_but_a_deep_one_keeps_it(monkeypatch):
    import players.tournament_equity_bot as module

    monkeypatch.setattr(module, "estimate_equity", lambda **kwargs: 0.28)  # price is 0.25
    bot = module.ConfiguredTournamentEquityBot(committed_spr=1.5)
    plain = module.ConfiguredTournamentEquityBot()

    def act(player, stack):
        state = _river_call_state(300)
        state["stack_size"] = stack
        return player.get_action(state)[0]

    assert act(bot, 300) == "call"       # all-in call: equity beats the price
    assert act(plain, 300) == "fold"     # old margin (river + 3-bet pot) folds it
    assert act(bot, 30000) == "fold"     # deep stacks keep the margin


def test_strong_range_order_puts_ak_in_a_five_bet_range_and_small_pairs_out():
    from engine.pokerstove_equity import _hand_class, _range_filtered_hands

    deck = [rank + suit for rank in "23456789TJQKA" for suit in "cdhs"]
    strong = {_hand_class(*hand) for hand in _range_filtered_hands(deck, 0.05, "strong")}
    old = {_hand_class(*hand) for hand in _range_filtered_hands(deck, 0.05)}
    assert {"AA", "KK", "AKs", "AKo"} <= strong and not {"44", "55"} & strong
    assert "44" in old and "AKo" not in old  # the old order, kept for older configs


def _river_bet_state():
    """Hero bet the flop and turn, the opponent called both and checks the river."""

    def act(player, action, street, amount=0, call=0, pot=0):
        return {"type": "action", "player": player, "action": action, "street": street,
                "amount": amount, "call_amount": call, "pot_size": pot}

    events = [
        {"type": "hand_start", "players": [{"name": "hero"}, {"name": "v"}]},
        act("hero", "raise", "preflop", 250, 150, 150), act("v", "call", "preflop", 150, 150, 400),
        act("v", "check", "flop", 0, 0, 550), act("hero", "raise", "flop", 350, 0, 550),
        act("v", "call", "flop", 350, 350, 900),
        act("v", "check", "turn", 0, 0, 1250), act("hero", "raise", "turn", 900, 0, 1250),
        act("v", "call", "turn", 900, 900, 2150),
        act("v", "check", "river", 0, 0, 3050),
    ]
    state = _bot_state(["Th", "Ts"], ["Kd", "8d", "4s", "2c", "7h"], villain_continue=0.58)
    state.update({"_hand_events": events, "pot_size": 3050, "stack_size": 8500})
    return state


@pytest.mark.parametrize("by_street", [False, True])
def test_river_bets_cut_the_range_street_by_street_when_asked(monkeypatch, by_street):
    import players.tournament_equity_bot as module

    seen = []

    def fake_equity(**kwargs):
        seen.append(kwargs["board_keep"])
        return 0.4

    monkeypatch.setattr(module, "estimate_equity", fake_equity)
    bot = module.ConfiguredTournamentEquityBot(
        postflop_betting={"by_street": by_street},
        postflop_narrowing={"by_street": True, "adaptive": False},
    )
    state = _river_bet_state()
    bot.get_action(state)
    assert state["_bot_tool_event"]["equity"] == 0.4
    assert seen[0] == 1.0  # the plain estimate: nothing to call, no narrowing
    now, bets = seen[1], [keep for keep in seen[2:] if keep != seen[1]]
    assert bets, "each bet size asks for the continuing range"
    if not by_street:
        # one cut of all calls at once on the river board: 0.7 * 0.7
        assert now == (0.5,) and all(isinstance(keep[0], float) for keep in bets)
        return
    # (flop, turn, river, bluff): each call cuts its own street, the river is
    # still whole until hero's bet, whose continue share cuts the river alone
    assert now == ((0.7, 0.7, 1.0, 0.0),)
    for (entry,) in bets:
        assert entry[:2] == (0.7, 0.7) and entry[2] < 1.0 and entry[3] == 0.0


def _river_bluff_catch_state():
    """Hero called the flop and turn bets; the opponent bets the river."""

    def act(player, action, street, amount=0, call=0, pot=0):
        return {"type": "action", "player": player, "action": action, "street": street,
                "amount": amount, "call_amount": call, "pot_size": pot}

    events = [
        {"type": "hand_start", "players": [{"name": "hero"}, {"name": "v"}]},
        act("v", "raise", "preflop", 250, 150, 150), act("hero", "call", "preflop", 150, 150, 400),
        act("hero", "check", "flop", 0, 0, 550), act("v", "raise", "flop", 350, 0, 550),
        act("hero", "call", "flop", 350, 350, 900),
        act("hero", "check", "turn", 0, 0, 1250), act("v", "raise", "turn", 900, 0, 1250),
        act("hero", "call", "turn", 900, 900, 2150),
        act("hero", "check", "river", 0, 0, 3050), act("v", "raise", "river", 1500, 0, 3050),
    ]
    state = _bot_state(["Ks", "Qh"], ["Kd", "8d", "4s", "2c", "7h"], villain_continue=0.58)
    state.update({"_hand_events": events, "pot_size": 4550, "stack_size": 7500, "call_amount": 1500})
    return state


@pytest.mark.parametrize("rule", [None, {"weight": 1.0, "margin": 0.05}, {"weight": 0.5, "margin": 0.05}])
def test_river_bluff_catch_ranks_calls_by_the_pre_bet_range(monkeypatch, rule):
    import players.tournament_equity_bot as module

    def fake_equity(**kwargs):
        (entry,) = kwargs["board_keep"]
        # (flop, turn, river, bluff): the river bet cut leaves a bluff-catcher
        # under the price; before the bet it is well ahead of it
        return 0.40 if entry[2] == 1.0 and entry[3] == 0.0 else 0.15

    monkeypatch.setattr(module, "estimate_equity", fake_equity)
    bot = module.ConfiguredTournamentEquityBot(
        postflop_narrowing={"by_street": True, "adaptive": False, "river_bluff_scale": 1.0},
        river_call_margin=0.0,
        river_bluff_catch=rule,
    )
    state = _river_bluff_catch_state()
    action, _ = bot.get_action(state)
    events = [event for event in state.get("_bot_tool_events") or [] if event["tool"] == "river_bluff_catch"]
    if rule is None:
        assert action == "fold" and not events  # 0.15 < price 1500 / 7550 = 0.199
        return
    expected = 0.5 * 0.15 + 0.5 * 0.35 if rule["weight"] == 0.5 else 0.35
    assert action == "call"
    assert events[0]["prebet_equity"] == 0.40 and events[0]["call_equity"] == pytest.approx(expected, abs=1e-3)


def test_river_bluff_catch_keeps_the_plain_equity_against_a_raise(monkeypatch):
    import players.tournament_equity_bot as module

    monkeypatch.setattr(module, "estimate_equity", lambda **kwargs: 0.15)
    bot = module.ConfiguredTournamentEquityBot(
        postflop_narrowing={"by_street": True, "adaptive": False},
        river_call_margin=0.0,
        river_bluff_catch={"weight": 1.0, "margin": 0.05},
    )
    state = _river_bluff_catch_state()
    state["_hand_events"] += [
        {"type": "action", "player": "hero", "action": "raise", "street": "river", "amount": 4000,
         "call_amount": 1500, "pot_size": 4550},
        {"type": "action", "player": "v", "action": "raise", "street": "river", "amount": 7500,
         "call_amount": 2500, "pot_size": 8550},
    ]
    action, _ = bot.get_action(state)
    assert action == "fold"
    assert not [event for event in state.get("_bot_tool_events") or [] if event["tool"] == "river_bluff_catch"]


def test_river_bluff_catch_rejects_unknown_keys():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    with pytest.raises(ValueError):
        ConfiguredTournamentEquityBot(river_bluff_catch={"wieght": 1.0})


BLUFFS = BettingConfig(bluff_equity=0.2)
AIR = lambda keep: 0.10 * keep  # bluffs a folder (test_air_bluffs_a_folder_but_never_a_calling_station)


def _bluff(book, seed, equity_by_keep=AIR):
    import random

    return choose_bet(
        pot=1000,
        max_bet=10000,
        min_bet=100,
        current_keeps={"v": 1.0},
        profiles={"v": _profile(0.25)},
        equity=lambda keeps: equity_by_keep(keeps[0]),
        config=BLUFFS,
        rng=random.Random(seed),
        bluff_book=book,
    )


@pytest.mark.parametrize("value_size", [0.33, 1.0])
def test_bluffs_take_the_sizes_hero_value_bets(value_size):
    # Plenty of value bets: every bluff spot bluffs, nearly always at the
    # value size, pot-sized ones included (polarized: nuts and air).
    book = {"spots": 0, "value": {value_size: 1000}}
    choices = [_bluff(book, seed) for seed in range(200)]
    assert all(choice.bluff_spot and choice.amount > 0 for choice in choices)
    assert sum(choice.size == pytest.approx(value_size) for choice in choices) >= 195
    assert {choice.menu for choice in choices} <= {0.33, 0.66, 1.0}


def test_bluffs_keep_to_the_budget_of_value_bets():
    # 100 value bets of 2/3 pot back 100 * 0.66 / 1.66 = 40 bluffs: about
    # 40% of 100 bluff spots bluff, and none without any value bets.
    rate = lambda book: sum(_bluff(book, seed).amount > 0 for seed in range(400)) / 400
    assert 0.3 < rate({"spots": 100, "value": {0.66: 100}}) < 0.5
    assert rate({"spots": 999, "value": {}}) < 0.01
    choice = _bluff({"spots": 999, "value": {}}, 0)
    assert choice.bluff_spot and "bluff_rate" in choice.options


def test_only_bluffs_use_the_book():
    medium = _bluff({"spots": 999, "value": {}}, 0, equity_by_keep=lambda keep: 0.5)
    assert not medium.bluff_spot and "bluff_rate" not in medium.options
    off = _choose(AIR, _profile(0.25))  # bluff_equity 0: each hand picks its size
    assert not off.bluff_spot and off.amount > 0 and off.size < CONFIG.big_size


def test_bluff_prior_is_parsed_and_checked():
    config = BettingConfig.from_mapping({"bluff_equity": 0.2, "bluff_prior": {"river": {"spots": 5, "value": {"0.33": 4}}}})
    assert config.bluff_prior == {"river": {"spots": 5.0, "value": {0.33: 4.0}}}
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"bluff_prior": {"preflop": {"spots": 1}}})
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"bluff_prior": {"river": {"bluffs": 1}}})


def test_bot_counts_its_value_bets_in_the_book_from_the_prior():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    prior = {"flop": {"spots": 3, "value": {"0.33": 2}}}
    bot = ConfiguredTournamentEquityBot(postflop_betting={"bluff_equity": 0.2, "bluff_prior": prior})
    state = _bot_state(["7s", "7d"], ["7h", "Kc", "2d"], villain_continue=0.9)
    action, amount = bot.get_action(state)
    assert action == "raise"
    book = bot._bluff_books[3]
    assert book["spots"] == 3 and sum(book["value"].values()) == 3  # the set's value bet
    assert bot.postflop_betting.bluff_prior["flop"]["value"] == {0.33: 2.0}  # the prior is not changed


@pytest.mark.parametrize(
    "hole, board, expected",
    [
        (["Ah", "5h"], ["Kh", "9h", "2c"], True),  # nut flush draw
        (["8s", "9d"], ["Tc", "Jh", "2s"], True),  # open-ended
        (["Ks", "Qd"], ["Jc", "Th", "2s", "3d"], True),  # open-ended on the turn
        (["As", "2d"], ["3c", "4h", "Ks"], False),  # wheel draw: one end
        (["8s", "9d"], ["Tc", "Jh", "Qs"], False),  # a made straight
        (["Kh", "Qh"], ["2h", "7h", "9h"], False),  # a made flush
        (["2c", "3d"], ["Ts", "Js", "Qs"], False),  # the draw is all on the board
        (["8s", "9d"], ["Tc", "Jh", "2s", "3d", "4c"], False),  # the river: no draws
    ],
)
def test_strong_draws_are_flush_and_open_ended_draws_with_a_hole_card(hole, board, expected):
    from engine.board_texture import strong_draw

    assert strong_draw(hole, board) is expected


def test_semi_bluff_draws_bluff_through_the_book_and_may_bet_big():
    import random

    config = BettingConfig(bluff_equity=0.2, semi_bluff_draws=True)
    draw = lambda keep: 0.35 if keep >= 0.99 else 0.25  # a draw that folds out better hands
    kwargs = dict(
        pot=1000, max_bet=10000, min_bet=100, current_keeps={"v": 1.0}, profiles={"v": _profile(0.25)},
        equity=lambda keeps: draw(keeps[0]), config=config, bluff_book={"spots": 0, "value": {1.0: 1000}},
    )
    as_draw = [choose_bet(rng=random.Random(seed), draw=True, **kwargs) for seed in range(50)]
    assert all(choice.bluff_spot for choice in as_draw)
    assert sum(choice.size == pytest.approx(1.0) for choice in as_draw) >= 45
    plain = choose_bet(rng=random.Random(0), draw=False, **kwargs)
    assert not plain.bluff_spot and plain.size < config.big_size  # a 0.35 hand may not bet big
    off = choose_bet(rng=random.Random(0), draw=True, **dict(kwargs, config=BettingConfig(bluff_equity=0.2)))
    assert not off.bluff_spot


def test_semi_bluff_min_size_keeps_draws_to_the_big_sizes():
    import random

    config = BettingConfig(bluff_equity=0.2, semi_bluff_draws=True, semi_bluff_min_size=0.9)
    draw = lambda keep: 0.35 if keep >= 0.99 else 0.25
    kwargs = dict(
        pot=1000, max_bet=10000, min_bet=100, current_keeps={"v": 1.0}, profiles={"v": _profile(0.25)},
        equity=lambda keeps: draw(keeps[0]), config=config, bluff_book={"spots": 0, "value": {0.33: 1000, 1.0: 1}},
    )
    bets = [choose_bet(rng=random.Random(seed), draw=True, **kwargs) for seed in range(40)]
    assert all(choice.size >= 0.9 for choice in bets if choice.amount > 0)
    air = dict(kwargs, equity=lambda keeps: 0.1)  # plain air still follows the value bets' sizes
    assert any(choose_bet(rng=random.Random(seed), **air).size < 0.5 for seed in range(40))


def test_turn_bluff_limits_cut_the_rate_and_size_of_pure_bluffs_only():
    import random
    from dataclasses import replace

    limited = replace(BLUFFS, bluff_rate_scale={"turn": 0.25}, bluff_max_size={"turn": 0.33})

    def bluff(config, street, seed, equity_by_keep=AIR):
        return choose_bet(
            pot=1000, max_bet=10000, min_bet=100, current_keeps={"v": 1.0}, profiles={"v": _profile(0.25)},
            equity=lambda keeps: equity_by_keep(keeps[0]), config=config, rng=random.Random(seed),
            bluff_book={"spots": 0, "value": {1.0: 1000}}, street=street,
        )

    turn = [bluff(limited, "turn", seed) for seed in range(400)]
    rate = sum(choice.amount > 0 for choice in turn) / 400
    assert 0.15 < rate < 0.35
    assert {choice.menu for choice in turn if choice.amount > 0} == {0.33}
    river = [bluff(limited, "river", seed) for seed in range(50)]
    assert all(choice.amount > 0 for choice in river)  # other streets unchanged
    assert BettingConfig.from_mapping({"bluff_max_size": {"turn": 0.33}}).bluff_max_size == {"turn": 0.33}
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"bluff_rate_scale": {"preflop": 0.5}})


def _turn_bet_state(hole, board):
    state = _bot_state(hole, board, villain_continue=0.6)
    state["_hand_events"].append({
        "type": "action", "player": "v", "action": "raise", "street": "turn",
        "amount": 600, "call_amount": 0, "pot_size": 600,
    })
    state["call_amount"] = 600
    state["pot_size"] = 1200
    state["preflop_spot_type"] = "three_bet"
    return state


def test_turn_fold_floor_calls_a_strong_hand_the_range_model_would_fold(monkeypatch):
    import players.tournament_equity_bot as module

    monkeypatch.setattr(module, "estimate_equity", lambda **kwargs: 0.18)
    plain = module.ConfiguredTournamentEquityBot(turn_call_margin=0.0)
    floored = module.ConfiguredTournamentEquityBot(turn_call_margin=0.0, turn_fold_floor=0.86)
    overpair = lambda: _turn_bet_state(["Qh", "Qc"], ["2d", "2s", "Jc", "8d"])  # beats ~90% of combos
    assert plain.get_action(overpair())[0] == "fold"
    state = overpair()
    assert floored.get_action(state)[0] == "call"
    assert [event["tool"] for event in state["_bot_tool_events"]] == ["turn_fold_floor"]
    weak = _turn_bet_state(["9h", "9c"], ["2d", "2s", "Jc", "Kd"])  # under two overcards
    assert floored.get_action(weak)[0] == "fold"


def test_board_strength_counts_combos_beaten():
    from engine.pokerstove_equity import board_strength

    assert board_strength(["Qh", "Qc"], ["2d", "2s", "Jc", "8d"]) == pytest.approx(0.896, abs=0.001)
    assert board_strength(["2h", "3c"], ["Ad", "Ks", "Jc", "8d"]) < 0.05
    assert board_strength([Card.new("Ah"), Card.new("Ac")], [Card.new(c) for c in ["Ad", "Ks", "Jc"]]) > 0.98  # top set: only QT straights, KK and JJ beat it


def test_street_sizes_add_overbets_on_that_street_only():
    config = BettingConfig.from_mapping({"street_sizes": {"river": [0.33, 0.66, 1.0, 2.0]}})
    nuts = lambda keep: 0.99
    kw = dict(pot=1000, max_bet=10000, min_bet=100, current_keeps={"v": 1.0},
              profiles={"v": _profile(1.0)}, equity=nuts, config=config)
    assert choose_bet(street="river", **kw).size == pytest.approx(2.0)  # a station pays the overbet
    assert choose_bet(street="turn", **kw).size == pytest.approx(1.0)
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"street_sizes": {"preflop": [1.0]}})


def test_overbets_need_overbet_min_equity_unless_a_station_calls():
    config = BettingConfig.from_mapping({"street_sizes": {"river": [0.33, 0.66, 1.0, 2.0]}, "overbet_min_equity": 0.9})
    strong = lambda keep: 0.8
    kw = dict(pot=1000, max_bet=10000, min_bet=100, current_keeps={"v": 1.0}, equity=strong, config=config, street="river")
    assert choose_bet(profiles={"v": _profile(0.6)}, **kw).size <= 1.0
    assert "2.00" not in choose_bet(profiles={"v": _profile(0.6)}, **kw).options
    assert choose_bet(profiles={"v": _profile(1.0)}, **kw).size == pytest.approx(2.0)
