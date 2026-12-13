from engine import review_report


def _row(t, hand, street, review, board=None):
    return {"t": t, "hand": hand, "street": street, "board": board, "pot_bb": 6.5 if board else None, "call_bb": 0,
            "hero": {"position": "BB", "stack_bb": 100.0, "hole_cards": ["6d", "5d"]}, "review": review}


def test_page_marks_the_loss_and_shows_the_real_bet_size():
    rows = [
        _row(94, 0, "preflop", {"status": "ok", "line": [{"p": "HJ", "a": "raise", "to": 3.0}],
                                "actions": [{"label": "Call 2.5", "freq": 0.7, "ev_bb": -0.7},
                                            {"label": "Fold", "freq": 0.3, "ev_bb": -1.0}],
                                "recommend": "Call 2.5", "taken": {"a": "fold"}, "taken_label": "Fold",
                                "taken_freq": 0.3, "loss_bb": 0.3}),
        _row(134, 1, "river", {"status": "ok", "actions": [{"label": "Bet 8.58 (75%)", "freq": 1.0, "ev_bb": 15.4}],
                               "recommend": "Bet 8.58 (75%)", "taken": {"a": "bet", "to": 6.0},
                               "taken_label": "Bet 8.58 (75%)", "taken_freq": 1.0, "loss_bb": 0.0,
                               "size_note": "size 6 where the solver's is 8.58"}, board=["6s", "4d", "Kh", "Qc", "5s"]),
        _row(200, 2, "flop", {"status": "pending", "why": "multiway"}, board=["2c", "3c", "4c"]),
    ]
    page = review_report.render(rows, "test", video="a b.mkv")
    assert page.startswith("<!DOCTYPE html>")
    assert page.count('<section id="h') == 3
    assert "−0.30 bb" in page and 'class="hand leak"' in page
    assert "you: <b>Bet 6</b>" in page
    assert "multiway" in page and 'data-t="134"' in page
