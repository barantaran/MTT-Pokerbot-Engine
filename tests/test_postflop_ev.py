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
