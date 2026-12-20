from engine import spot_review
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


def _frame(t, cards, stack, names, bet=None, position="CO", status="active", board=()):
    players = [{"seat_index": i, "name": n, "stack_bb": 100.0} for i, n in enumerate(names)]
    return {"t": t, "spot_state": {"hero": {"hole_cards": list(cards), "stack_bb": stack, "current_bet_bb": bet,
                                            "position": position, "status": status},
                                   "players": players, "board": list(board), "pot_bb": 1.5}}


TABLE_A = ["me_hero", "alpha_one", "bravo_two", "charlie_3"]
TABLE_B = ["me_hero", "delta_four", "echo_five", "foxtrot_6"]


def _decision(cards, stack, call, names, bet=None):
    row = _frame(10.0, cards, stack, names, bet=bet)
    row["spot_state"]["call_amount_bb"] = call
    return {"t_start": 5.0, "t_end": 10.0, "spot_state": row["spot_state"]}


def test_raise_read_from_the_stack_when_the_bet_chip_is_unread():
    spot_review.HERO_KEYS.clear(); spot_review.HERO_KEYS.add("meh")
    frames = [_frame(11.0, ["Ac", "3c"], 97.5, TABLE_A)]
    taken = spot_review.read_taken(frames, _decision(["Ac", "3c"], 100.0, 1.0, TABLE_A))
    assert taken == {"a": "raise", "to": 2.5}


def test_fold_read_from_the_next_hand_and_not_from_its_fold():
    spot_review.HERO_KEYS.clear(); spot_review.HERO_KEYS.add("meh")
    frames = [
        _frame(11.0, ["9s", "6h"], 112.0, TABLE_B),          # the other table
        _frame(30.0, ["7s", "5s"], 106.0, TABLE_A, position="SB"),  # next hand, SB chip unread
        _frame(31.0, [], 106.0, TABLE_A, status="folded"),    # its fold, not ours
    ]
    taken = spot_review.read_taken(frames, _decision(["9d", "6h"], 106.5, 1.5, TABLE_A, bet=1.0))
    assert taken["a"] == "fold"
    frames[1] = _frame(30.0, ["7s", "5s"], 108.0, TABLE_A, position="BTN")
    assert spot_review.read_taken(frames, _decision(["Ad", "Ts"], 106.5, 1.0, TABLE_A))["a"] == "raise"


def _bot_spot():
    return {
        "source_frame": "x", "site": "pokerok", "board": [], "board_card_count": 0,
        "pot_bb": 1.5, "call_amount_bb": 1.0, "dealer_seat_index": 3,
        "hero": {"seat_index": 0, "position": "UTG", "hole_cards": ["As", "Ah"],
                 "stack_bb": 100.0, "current_bet_bb": 0.0, "status": "active"},
        "players": [
            {"seat_index": i, "name": f"p{i}", "stack_bb": 100.0, "status": "active", "position": pos,
             "current_bet_bb": {"SB": 0.5, "BB": 1.0}.get(pos)}
            for i, pos in enumerate(["UTG", "HJ", "CO", "BTN", "SB", "BB"])
        ],
    }


def test_bot_review_grades_the_bot_against_the_solver():
    from engine import spot_review

    actions = [{"label": "Fold", "kind": "fold", "freq": 0.0, "ev_bb": 0.0},
               {"label": "Raise 2.5", "kind": "raise", "to": 2.5, "freq": 1.0, "ev_bb": 1.2}]
    rows = [{"t_start": 0, "street": "preflop", "spot_state": _bot_spot(),
             "review": {"status": "ok", "actions": actions}}]
    spot_review.bot_review(rows, "conf_cash_reg_v30")
    bot = rows[0]["review"]["bot"]
    assert bot["name"] == "conf_cash_reg_v30"
    assert bot["action"].startswith(("Raise", "Allin"))
    assert bot["taken_label"] == "Raise 2.5" and bot["loss_bb"] == 0.0
    assert "bot: Raise" in spot_review.bot_note(rows[0]["review"])


def test_review_refuses_a_file_still_being_written(tmp_path):
    import os
    import time

    import pytest

    from engine import spot_review

    path = tmp_path / "s.decisions.jsonl"
    path.write_text("")
    with pytest.raises(SystemExit, match="finished session only"):
        spot_review.refuse_unfinished(path)
    old = time.time() - 600
    os.utime(path, (old, old))
    spot_review.refuse_unfinished(path)
