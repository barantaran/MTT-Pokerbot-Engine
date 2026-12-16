"""Postflop range narrowing: actions -> kept share -> narrowed opponent range."""

import pytest
from treys import Card

from engine.pokerstove_equity import (
    _narrow_on_board,
    _range_filtered_hands,
    _FULL_DECK,
    estimate_equity,
)
from engine.range_narrowing import NarrowingConfig, action_keep, keep_fraction, opponent_keeps

CONFIG = NarrowingConfig()


def _act(player, action, street, *, amount=0, call_amount=0, pot_size=100):
    return {
        "type": "action",
        "player": player,
        "action": action,
        "street": street,
        "amount": amount,
        "call_amount": call_amount,
        "pot_size": pot_size,
    }


def _start(*names):
    return {"type": "hand_start", "players": [{"name": name} for name in names]}


def test_bigger_bets_and_raises_keep_less_of_the_range():
    small = action_keep(_act("v", "raise", "flop", amount=30, pot_size=100), CONFIG)
    medium = action_keep(_act("v", "raise", "flop", amount=66, pot_size=100), CONFIG)
    large = action_keep(_act("v", "raise", "flop", amount=120, pot_size=100), CONFIG)
    raise_over_bet = action_keep(_act("v", "raise", "flop", amount=300, call_amount=100), CONFIG)
    assert small > medium > large > raise_over_bet
    assert action_keep(_act("v", "call", "flop", amount=50, call_amount=50), CONFIG) == CONFIG.call_bet


def test_checks_keep_the_whole_range():
    assert action_keep(_act("v", "check", "turn"), CONFIG) == 1.0


def test_only_postflop_actions_of_live_opponents_count():
    events = [
        _start("hero", "v1", "v2", "v3"),
        _act("v1", "raise", "preflop", amount=250),  # preflop: already in the preflop range
        _act("v2", "call", "preflop", amount=250, call_amount=250),
        _act("v3", "fold", "preflop"),
        _act("v1", "raise", "flop", amount=400, pot_size=600),  # medium bet
        _act("hero", "raise", "flop", amount=1200, call_amount=400),  # hero's own action: ignored
        _act("v2", "call", "flop", amount=1200, call_amount=1200),
    ]
    keeps = opponent_keeps(events, "hero", CONFIG)
    assert set(keeps) == {"v1", "v2"}
    assert keeps["v1"] == pytest.approx(CONFIG.medium_bet)
    assert keeps["v2"] == pytest.approx(CONFIG.call_bet)


def test_keep_fraction_combines_streets_and_respects_the_floor():
    flop_turn_river = [
        _start("hero", "v"),
        _act("v", "raise", "flop", amount=60, pot_size=100),
        _act("v", "raise", "turn", amount=150, pot_size=220),
        _act("v", "raise", "river", amount=500, pot_size=520),
    ]
    expected = CONFIG.medium_bet * CONFIG.medium_bet * CONFIG.large_bet
    assert keep_fraction(flop_turn_river, "hero", CONFIG) == (pytest.approx(round(expected / 0.05) * 0.05),)
    raises = [_start("hero", "v")] + [
        _act("v", "raise", street, amount=900, call_amount=300) for street in ("flop", "turn", "river")
    ]
    assert keep_fraction(raises, "hero", CONFIG) == (CONFIG.floor,)


def test_narrowing_off_or_no_events_keeps_everything():
    assert keep_fraction([_act("v", "raise", "flop", amount=100)], "hero", None) == 1.0
    assert keep_fraction([], "hero", CONFIG) == 1.0
    assert NarrowingConfig.from_mapping(None) is None
    assert NarrowingConfig.from_mapping({"enabled": False}) is None
    with pytest.raises(ValueError):
        NarrowingConfig.from_mapping({"call_bett": 0.5})


def test_narrowed_range_keeps_strong_hands_and_draws_and_drops_air():
    board = ("Ah", "8h", "7c")
    available = [card for card in _FULL_DECK if card not in board]
    full = _range_filtered_hands(available, 1.0)
    kept = set(_narrow_on_board(full, board, 0.25))
    assert ("As", "Ad") in kept or ("Ad", "As") in kept  # set
    assert any({first, second} == {"Ks", "Ac"} for first, second in kept)  # top pair
    assert any({first, second} == {"Kh", "2h"} for first, second in kept)  # nut flush draw
    assert not any({first, second} == {"3s", "2d"} for first, second in kept)  # air
    assert len(kept) == round(len(full) * 0.25)


def test_open_ended_draws_survive_one_large_bet_but_gutshots_do_not():
    board = ("9h", "8d", "2c")
    available = [card for card in _FULL_DECK if card not in board]
    kept = {frozenset(hand) for hand in _narrow_on_board(_range_filtered_hands(available, 1.0), board, 0.35)}
    assert frozenset(("Js", "Tc")) in kept
    assert frozenset(("7s", "6c")) in kept
    assert frozenset(("Qs", "Jc")) not in kept


def test_board_keep_one_reproduces_the_old_estimate_and_narrowing_lowers_a_bluff_catcher():
    hole = [Card.new("8s"), Card.new("6s")]  # middle pair on A-8-7
    board = [Card.new("Ah"), Card.new("8d"), Card.new("2c")]
    base = estimate_equity(hole, board, 2, opponent_range_pct=0.4)
    assert estimate_equity(hole, board, 2, opponent_range_pct=0.4, board_keep=1.0) == base
    narrowed = estimate_equity(hole, board, 2, opponent_range_pct=0.4, board_keep=0.3)
    assert narrowed < base - 0.15


def test_bot_without_narrowing_never_narrows():
    from players.tournament_equity_bot import ConfiguredTournamentEquityBot

    state = {
        "player_id": "hero",
        "call_amount": 500,
        "_hand_events": [_start("hero", "v"), _act("v", "raise", "flop", amount=500, pot_size=400)],
    }
    assert ConfiguredTournamentEquityBot()._board_keep(state, 3) == 1.0
    narrowing = ConfiguredTournamentEquityBot(postflop_narrowing=True)
    assert narrowing._board_keep(state, 3) == (CONFIG.large_bet,)
    assert narrowing._board_keep(state, 0) == 1.0
    # By default the bot's own bets (nothing to call) use the whole range.
    assert narrowing._board_keep({**state, "call_amount": 0}, 3) == 1.0
    always = ConfiguredTournamentEquityBot(postflop_narrowing={"apply_when": "always"})
    assert always._board_keep({**state, "call_amount": 0}, 3) == (CONFIG.large_bet,)


def _profile(*, unbet=0, bet_rate=0.0, faced=0, continue_vs_bet=0.0, raise_vs_bet=0.0):
    return {
        "unbet_decisions": unbet,
        "bet_rate": bet_rate,
        "faced_bets": faced,
        "continue_vs_bet": continue_vs_bet,
        "raise_vs_bet": raise_vs_bet,
    }


def test_a_calling_station_keeps_its_whole_range_when_it_calls():
    call = _act("v", "call", "turn", amount=300, call_amount=300)
    station = _profile(faced=400, continue_vs_bet=0.97)
    assert action_keep(call, CONFIG, station) > 0.9
    nit = _profile(faced=400, continue_vs_bet=0.35)
    assert action_keep(call, CONFIG, nit) < 0.45


def test_a_maniac_bettor_keeps_more_than_a_typical_bettor():
    bet = _act("v", "raise", "flop", amount=80, pot_size=100)
    maniac = _profile(unbet=400, bet_rate=0.85)
    typical = _profile(unbet=400, bet_rate=CONFIG.typical_bet_rate)
    assert action_keep(bet, CONFIG, maniac) > 0.9
    assert action_keep(bet, CONFIG, typical) == pytest.approx(CONFIG.medium_bet)


def test_a_small_sample_stays_near_the_typical_player():
    call = _act("v", "call", "flop", amount=50, call_amount=50)
    five_calls = _profile(faced=5, continue_vs_bet=1.0)
    assert action_keep(call, CONFIG, five_calls) == pytest.approx(
        (5 * 1.0 + CONFIG.prior_decisions * CONFIG.call_bet) / (5 + CONFIG.prior_decisions)
    )


def test_tracker_counts_postflop_decisions_per_player():
    from engine.game_stats import TableStatsTracker

    tracker = TableStatsTracker()
    tracker.observe_event({"type": "hand_start", "hand_id": 1, "players": [{"name": "a"}, {"name": "b"}]})
    for event in (
        _act("a", "check", "flop"),
        _act("b", "raise", "flop", amount=50),
        _act("a", "call", "flop", amount=50, call_amount=50),
        _act("a", "raise", "turn", amount=100),
        _act("b", "fold", "turn", call_amount=100),
    ):
        tracker.observe_event({**event, "hand_id": 1})
    a = tracker.postflop_snapshot("a")
    b = tracker.postflop_snapshot("b")
    assert (a["unbet_decisions"], a["bet_rate"], a["faced_bets"], a["continue_vs_bet"]) == (2, 0.5, 1, 1.0)
    assert (b["unbet_decisions"], b["bet_rate"], b["faced_bets"], b["continue_vs_bet"]) == (1, 1.0, 1, 0.0)


def test_multiway_gives_each_opponent_its_own_range():
    events = [
        _start("hero", "bettor", "caller"),
        _act("bettor", "raise", "flop", amount=90, pot_size=100),
        _act("caller", "call", "flop", amount=90, call_amount=90),
    ]
    station = {"caller": _profile(faced=500, continue_vs_bet=1.0)}
    each = keep_fraction(events, "hero", CONFIG, station)
    assert each == (CONFIG.large_bet, 1.0)
    shared = keep_fraction(events, "hero", NarrowingConfig(multiway="min"), station)
    assert shared == CONFIG.large_bet

    hole = [Card.new("Ks"), Card.new("Qd")]  # top pair on K-7-2
    board = [Card.new("Kh"), Card.new("7c"), Card.new("2d")]
    vs_each = estimate_equity(hole, board, 3, opponent_range_pct=0.5, board_keep=each, iterations=600)
    vs_shared = estimate_equity(hole, board, 3, opponent_range_pct=0.5, board_keep=shared, iterations=600)
    assert vs_each > vs_shared + 0.05


def test_per_opponent_shares_of_one_leave_the_estimate_unchanged():
    hole = [Card.new("8s"), Card.new("6s")]
    board = [Card.new("Ah"), Card.new("8d"), Card.new("2c")]
    base = estimate_equity(hole, board, 3, opponent_range_pct=0.4)
    assert estimate_equity(hole, board, 3, opponent_range_pct=0.4, board_keep=(1.0, 1.0)) == base


def test_a_river_bet_range_is_polarized_with_the_weakest_hands():
    board = ("Ah", "8h", "7c", "2d", "Ks")
    available = [card for card in _FULL_DECK if card not in board]
    full = _range_filtered_hands(available, 1.0)
    value = {frozenset(hand) for hand in _narrow_on_board(full, board, 0.2)}
    polar = {frozenset(hand) for hand in _narrow_on_board(full, board, 0.2, 0.3)}
    assert len(polar) == len(value)
    assert frozenset(("4s", "3c")) in polar and frozenset(("4s", "3c")) not in value  # air bluffs
    assert frozenset(("As", "Ad")) in polar  # still the value
    flop = board[:3]
    assert _narrow_on_board(full, flop, 0.2, 0.3) == _narrow_on_board(full, flop, 0.2)  # turn and river only


def test_river_bluff_share_follows_the_bet_size_and_only_the_bettor():
    config = NarrowingConfig(river_bluff_scale=1.0)
    pot_bet = [
        _start("hero", "v", "w"),
        _act("v", "raise", "river", amount=100, pot_size=100),
        _act("w", "call", "river", amount=100, call_amount=100, pot_size=200),
    ]
    entries = keep_fraction(pot_bet, "hero", config)
    pairs = [entry for entry in entries if isinstance(entry, tuple)]
    assert len(pairs) == 1 and pairs[0][1] == pytest.approx(1 / 3, abs=0.01)  # the bettor only
    assert keep_fraction(pot_bet, "hero", NarrowingConfig()) == tuple(
        entry[0] if isinstance(entry, tuple) else entry for entry in entries
    )  # off by default


def test_bluffs_in_the_river_range_raise_a_bluff_catcher():
    hole = [Card.new("Qs"), Card.new("Qd")]
    board = [Card.new(card) for card in ("Ah", "8h", "7c", "2d", "Ks")]
    value_only = estimate_equity(hole, board, 2, opponent_range_pct=0.4, board_keep=(0.2,))
    polarized = estimate_equity(hole, board, 2, opponent_range_pct=0.4, board_keep=((0.2, 0.3),))
    assert polarized > value_only + 0.15


def test_postflop_snapshot_splits_rates_by_street():
    from engine.game_stats import TableStatsTracker

    tracker = TableStatsTracker()
    events = [{"type": "hand_start", "hand_id": 1, "players": [{"name": "a"}, {"name": "b"}]}]
    for street, action in (("flop", "call"), ("turn", "call"), ("river", "fold"), ("river", "fold")):
        events.append({"type": "action", "hand_id": 1, "player": "a", "street": street,
                       "action": action, "amount": 10 if action == "call" else 0, "call_amount": 10})
    for event in events:
        tracker.observe_event(event)
    snap = tracker.postflop_snapshot("a")
    assert snap["faced_bets"] == 4 and snap["continue_vs_bet"] == 0.5
    assert snap["by_street"]["flop"]["continue_vs_bet"] == 1.0
    assert snap["by_street"]["river"]["faced_bets"] == 2
    assert snap["by_street"]["river"]["continue_vs_bet"] == 0.0


def test_street_profile_blends_street_rate_with_overall():
    from engine.range_narrowing import street_profile

    profile = {"faced_bets": 100, "continue_vs_bet": 0.6, "unbet_decisions": 0, "bet_rate": 0.0,
               "raise_vs_bet": 0.1,
               "by_street": {"river": {"faced_bets": 20, "continue_vs_bet": 0.3, "raise_vs_bet": 0.1,
                                       "unbet_decisions": 0, "bet_rate": 0.0}}}
    assert street_profile(profile, "river", 0.0) is profile
    river = street_profile(profile, "river", 20.0)
    assert abs(river["continue_vs_bet"] - 0.45) < 1e-9
    assert river["faced_bets"] == 100
    assert street_profile(profile, "flop", 20.0) == profile


def test_type_blend_without_types_is_the_plain_blend():
    from engine.range_narrowing import type_blend

    assert abs(type_blend(1.0, 10, 0.58, 40) - (10 + 0.58 * 40) / 50) < 1e-12
    assert type_blend(0.5, 0, 0.58, 40, (0.3, 0.95), 0.02) == 0.58


def test_type_blend_spots_a_station_quickly_but_not_a_lucky_regular():
    from engine.range_narrowing import type_blend

    types, weight = (0.30, 0.95), 0.02
    assert type_blend(1.0, 15, 0.58, 40, types, weight) > 0.9  # 15 calls in a row
    assert type_blend(1.0, 3, 0.58, 40, types, weight) < 0.66  # 3 in a row: still typical
    typical = type_blend(0.7, 20, 0.58, 40)
    assert abs(type_blend(0.7, 20, 0.58, 40, types, weight) - typical) < 0.01
    assert type_blend(0.25, 40, 0.58, 40, types, weight) < 0.3  # a folder


def test_types_reach_continue_share_and_reject_bad_weights():
    import pytest
    from engine.postflop_ev import BettingConfig, continue_share

    station = {"continue_vs_bet": 1.0, "faced_bets": 15}
    plain = BettingConfig()
    typed = BettingConfig.from_mapping({"continue_types": [0.3, 0.95], "type_weight": 0.02})
    assert continue_share(station, 0.66, typed) > continue_share(station, 0.66, plain) + 0.2
    with pytest.raises(ValueError):
        BettingConfig.from_mapping({"continue_types": [0.3, 0.95], "type_weight": 0.4})


def test_by_street_entries_keep_each_streets_share():
    events = [
        {"type": "hand_start", "players": [{"name": "hero"}, {"name": "v"}]},
        _act("v", "raise", "flop", amount=60, pot_size=100),
        _act("v", "raise", "turn", amount=150, pot_size=220),
        _act("v", "raise", "river", amount=400, pot_size=520),
    ]
    config = NarrowingConfig(by_street=True, river_bluff_scale=1.0, adaptive=False)
    (entry,) = keep_fraction(events, "hero", config)
    assert len(entry) == 4 and all(value < 1.0 for value in entry[:3]) and entry[3] > 0
    flat = keep_fraction(events, "hero", NarrowingConfig(river_bluff_scale=1.0, adaptive=False))
    assert abs(entry[0] * entry[1] * entry[2] - flat[0][0]) < 0.06


def test_street_cut_keeps_turn_value_hands_after_a_scare_river():
    from engine.pokerstove_equity import _narrow_entry, _narrow_on_board, _range_filtered_hands, _FULL_DECK

    board = ("9h", "2c", "5d", "Qh", "As")
    deck = [card for card in _FULL_DECK if card not in board]
    base = _range_filtered_hands(deck, 1.0)
    by_street = _narrow_entry(base, board, (1.0, 0.3, 0.5, 0.0))
    at_once = _narrow_on_board(base, board, 0.15)
    queens = lambda hands: sum(1 for a, b in hands if ("Q" in a[0] or "Q" in b[0]) and "A" not in a[0] + b[0])
    assert queens(by_street) / len(by_street) > queens(at_once) / len(at_once)


def test_turn_bluff_share_adds_air_to_a_turn_bettors_range():
    from engine.pokerstove_equity import _narrow_entry, _range_filtered_hands, _FULL_DECK, estimate_equity

    events = [
        {"type": "hand_start", "players": [{"name": "hero"}, {"name": "v"}]},
        _act("v", "raise", "flop", amount=60, pot_size=100),
        _act("v", "raise", "turn", amount=220, pot_size=220),
    ]
    plain = NarrowingConfig(by_street=True, adaptive=False)
    (entry,) = keep_fraction(events, "hero", plain)
    assert len(entry) == 4
    polar = NarrowingConfig(by_street=True, adaptive=False, turn_bluff_scale=1.0)
    (bluffy,) = keep_fraction(events, "hero", polar)
    assert bluffy[:4] == entry and bluffy[4] == pytest.approx(1 / 3, abs=0.01)
    called = [events[0], _act("v", "raise", "flop", amount=60, pot_size=100), _act("v", "call", "turn", amount=150, pot_size=370)]
    assert len(keep_fraction(called, "hero", polar)[0]) == 4  # a turn call is not a bluff

    board = ("8h", "2s", "4c", "3d")
    deck = [card for card in _FULL_DECK if card not in board + ("Jc", "Js")]
    base = _range_filtered_hands(deck, 0.3)
    assert len(_narrow_entry(base, board, bluffy)) == len(_narrow_entry(base, board, entry))
    jacks = lambda keep: estimate_equity([Card.new("Jc"), Card.new("Js")], [Card.new(card) for card in board], 2, iterations=3000, opponent_range_pct=0.1, board_keep=keep)
    assert jacks((bluffy,)) > jacks((entry,)) + 0.12  # a 3-bet pot: JJ calls a barrel


def test_reraised_pot_keeps_more_of_a_tight_range():
    # v24 folded JJ on 8-2-4-3 to a pot-size turn bet in a 3-bet pot, where
    # the solver calls 100%: the per-bet cuts, made for a whole range, left a
    # 10% 3-bet range with sets and AA-QQ only.
    from engine.pokerstove_equity import estimate_equity

    events = [
        _start("hero", "v"),
        _act("hero", "raise", "preflop", amount=250, pot_size=150),
        _act("v", "raise", "preflop", amount=750, call_amount=250, pot_size=400),
        _act("hero", "call", "preflop", amount=500, call_amount=500, pot_size=1150),
        _act("v", "raise", "flop", amount=1238, pot_size=1650),
        _act("hero", "call", "flop", amount=1238, call_amount=1238, pot_size=2888),
        _act("v", "raise", "turn", amount=4126, pot_size=4126),
    ]
    plain = NarrowingConfig(by_street=True, adaptive=False)
    wider = NarrowingConfig(by_street=True, adaptive=False, reraised_keep_power=0.5)
    (cut,), (kept,) = keep_fraction(events, "hero", plain), keep_fraction(events, "hero", wider)
    assert kept[0] > cut[0] and kept[1] > cut[1]
    # a single-raised pot is unchanged
    single = [event for index, event in enumerate(events) if index not in (2, 3)]
    assert keep_fraction(single, "hero", plain) == keep_fraction(single, "hero", wider)

    board = [Card.new(card) for card in ("8h", "2s", "4c", "3d")]
    jacks = lambda keep: estimate_equity([Card.new("Jc"), Card.new("Js")], board, 2, iterations=3000, opponent_range_pct=0.1, board_keep=(keep,))
    assert jacks(cut) < 0.3 and jacks(kept) > 0.34  # the pot bet asks for 0.33


def test_reraised_keep_power_per_street():
    events = [
        _start("hero", "v"),
        _act("hero", "raise", "preflop", amount=250, pot_size=150),
        _act("v", "raise", "preflop", amount=750, call_amount=250, pot_size=400),
        _act("hero", "call", "preflop", amount=500, call_amount=500, pot_size=1150),
        _act("v", "raise", "flop", amount=1238, pot_size=1650),
        _act("v", "raise", "turn", amount=4126, pot_size=4126),
        _act("v", "raise", "river", amount=4000, pot_size=9000),
    ]
    plain = NarrowingConfig(by_street=True, adaptive=False)
    river = NarrowingConfig.from_mapping({"by_street": True, "adaptive": False, "reraised_keep_power": [1, 1, 0.5]})
    (cut,), (kept,) = keep_fraction(events, "hero", plain), keep_fraction(events, "hero", river)
    assert kept[:2] == cut[:2] and kept[2] > cut[2]
    with pytest.raises(ValueError):
        NarrowingConfig(reraised_keep_power=[1, 0.5]).street_powers()
