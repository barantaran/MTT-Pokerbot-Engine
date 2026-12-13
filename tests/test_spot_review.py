from engine.spot_review import limps, preflop_steps


def spot(hero_pos, hero_bet, others):
    players = [{"position": pos, "current_bet_bb": bet, "status": status} for pos, bet, status in others]
    players.append({"position": hero_pos, "current_bet_bb": hero_bet, "status": "active"})
    return {"hero": {"position": hero_pos, "current_bet_bb": hero_bet}, "players": players}


def test_bb_facing_an_open():
    steps = preflop_steps(spot("BB", 1.0, [("UTG", None, "folded"), ("HJ", 3.0, "in_hand"),
                                           ("CO", None, "folded"), ("BTN", None, "folded"), ("SB", 0.5, "folded")]))
    assert [(s["p"], s["a"]) for s in steps] == [("UTG", "fold"), ("HJ", "raise"), ("CO", "fold"),
                                                 ("BTN", "fold"), ("SB", "fold")]
    assert steps[1]["to"] == 3.0


def test_opener_facing_a_3bet():
    steps = preflop_steps(spot("CO", 2.5, [("UTG", None, "folded"), ("HJ", None, "folded"),
                                           ("BTN", 8.0, "in_hand"), ("SB", 0.5, "folded"), ("BB", 1.0, "folded")]))
    assert [(s["p"], s["a"], s["to"]) for s in steps] == [
        ("UTG", "fold", 0.0), ("HJ", "fold", 0.0), ("CO", "raise", 2.5), ("BTN", "raise", 8.0),
        ("SB", "fold", 0.5), ("BB", "fold", 1.0)]


def test_first_in_and_limp():
    assert preflop_steps(spot("UTG", None, [("HJ", None, "in_hand"), ("SB", 0.5, "in_hand"), ("BB", 1.0, "in_hand")])) == []
    steps = preflop_steps(spot("BTN", None, [("UTG", None, "folded"), ("HJ", None, "folded"), ("CO", 1.0, "in_hand"),
                                             ("SB", 0.5, "in_hand"), ("BB", 1.0, "in_hand")]))
    assert limps(steps) == ["CO"]


def test_bets_from_no_order_of_play_are_refused():
    # A live UTG with less in than the raise it already had to answer.
    assert preflop_steps(spot("BTN", None, [("UTG", 2.0, "in_hand"), ("HJ", 6.0, "in_hand"),
                                            ("CO", 1.0, "in_hand"), ("SB", 0.5, "in_hand"), ("BB", 1.0, "in_hand")])) is None


from engine.spot_review import _finish_preflop, _to_spot


def test_street_moves_to_the_hero_turn():
    assert _to_spot((0.0, 0.0, "hero"), (0.0, 0.0), True) == []
    assert _to_spot((0.0, 0.0, "villain"), (0.0, 0.0), False) == [("villain", "check", 0.0)]
    assert _to_spot((0.0, 0.0, "hero"), (0.0, 2.5), True) == [("hero", "check", 0.0), ("villain", "bet", 2.5)]
    assert _to_spot((0.0, 0.0, "villain"), (0.0, 3.0), False) == [("villain", "bet", 3.0)]
    assert _to_spot((0.0, 0.0, "hero"), (3.0, 9.0), True) == [("hero", "bet", 3.0), ("villain", "raise", 9.0)]


def test_preflop_finished_from_the_flop_pot():
    line = [{"p": "UTG", "a": "fold", "to": 0.0}, {"p": "HJ", "a": "raise", "to": 3.0},
            {"p": "CO", "a": "fold", "to": 0.0}, {"p": "BTN", "a": "fold", "to": 0.0}, {"p": "SB", "a": "fold", "to": 0.5}]
    called = _finish_preflop(line, None, "BB", "HJ", 6.5)
    assert called[-1] == {"p": "BB", "a": "call", "to": 3.0}
    three_bet = _finish_preflop(line, None, "BB", "HJ", 22.5)
    assert [(s["p"], s["a"], s["to"]) for s in three_bet[-2:]] == [("BB", "raise", 11.0), ("HJ", "call", 11.0)]
    assert _finish_preflop(line, None, "BB", "HJ", 4.0) is None
