from engine.solver_check import deal_of, deal_spread


def test_deal_of_drops_rotation_and_player():
    assert deal_of("duel_vs_baseline-920490-3-conf_cash_reg_v24_001") == "duel_vs_baseline-920490"


def test_deal_spread_counts_copies_of_one_deal_together():
    rows = [{"loss": 30.0, "hand": f"t-1-{rot}-p"} for rot in range(3)]
    rows += [{"loss": 1.0, "hand": f"t-{seed}-0-p"} for seed in range(2, 12)]
    deals = [f"t-{seed}" for seed in range(1, 21)]
    low, high, top = deal_spread(rows, deals, total_hands=100)
    assert abs(top - 90 / 100) < 1e-9
    assert low < 100 < high  # the 90 bb deal is in or out of a redraw: a wide range
