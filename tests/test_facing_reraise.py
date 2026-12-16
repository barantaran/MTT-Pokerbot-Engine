from __future__ import annotations

import json
import unittest
from pathlib import Path

from treys import Card

from engine.bot_factory import build_configurable_bots
from engine.open_charts import top_range_equity

CONFIGS = Path(__file__).resolve().parents[1] / "bot_configs"
BASE = "conf_mtt_eq_playerrange_samplecurve_icm_reraise_steal_scarebluff_openchart_defend_limpev"


def bot(name: str):
    spec = json.loads((CONFIGS / f"{name}.json").read_text())
    bots, _ = build_configurable_bots({}, {}, extra_specs=[spec])
    return bots[0]


def state(hand: str, **spot):
    base = {
        "hole_cards": [Card.new(hand[:2]), Card.new(hand[2:])],
        "board_cards": [],
        "blinds": {"small": 50, "big": 100},
        "table_stacks": [4000] * 9,
    }
    base.update(spot)
    return base


# 40 BB deep: the cutoff opened to 2.5 BB, the button 3-bet to 7.5 BB.
CO_VS_3BET = dict(
    pot_size=1150, stack_size=3750, call_amount=500, min_raise=500, active_players=2,
    preflop_spot_type="three_bet", current_bet=250, position="CO",
    opponent_position="BTN", opponent_stack_size=3250,
)
# The button 3-bet to 7.5 BB, the cutoff 4-bet to 18 BB.
BTN_VS_4BET = dict(
    pot_size=2700, stack_size=3250, call_amount=1050, min_raise=1050, active_players=2,
    preflop_spot_type="four_bet", current_bet=750, position="BTN",
    opponent_position="CO", opponent_stack_size=2200,
)
# The button shoved 20 BB over the cutoff's 2.5 BB open.
CO_VS_REJAM = dict(
    pot_size=2400, stack_size=3750, call_amount=1750, min_raise=1750, active_players=2,
    preflop_spot_type="all_in_pressure", current_bet=250, position="CO",
    opponent_position="BTN", opponent_stack_size=0,
)


class FacingReraiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = bot(BASE)
        cls.new = bot(f"{BASE}_vs3bet")

    def test_top_range_equity_orders_hands(self):
        self.assertGreater(top_range_equity("AA", 0.05), 0.8)
        self.assertGreater(top_range_equity("QQ", 0.05), top_range_equity("AKo", 0.05))
        # A wider range is easier to beat.
        self.assertGreater(top_range_equity("AJo", 0.20), top_range_equity("AJo", 0.05))

    def test_four_bet_at_40bb_is_a_jam_not_a_small_raise(self):
        # Old: re-raises the minimum (to 12.5 BB of 37.5), leaving 25 BB behind.
        for hand in ("QsQd", "AsKd"):
            self.assertEqual(self.old.get_action(state(hand, **CO_VS_3BET)), ("raise", 500), hand)
            self.assertEqual(self.new.get_action(state(hand, **CO_VS_3BET)), ("raise", 3250), hand)

    def test_suited_connectors_fold_to_a_3bet_out_of_position(self):
        # Old: calls 32% of all hands to a 3-bet, more than the cutoff opens.
        for hand in ("9s8s", "Ts9s", "6s6d"):
            self.assertEqual(self.old.get_action(state(hand, **CO_VS_3BET))[0], "call", hand)
            self.assertEqual(self.new.get_action(state(hand, **CO_VS_3BET))[0], "fold", hand)

    def test_ace_king_jams_over_a_4bet_at_40bb(self):
        # 18 BB of 40 in: old flats ace-king and ace-queen.
        for hand in ("AsKd", "AsQs", "TsTd"):
            self.assertEqual(self.old.get_action(state(hand, **BTN_VS_4BET))[0], "call", hand)
            self.assertEqual(self.new.get_action(state(hand, **BTN_VS_4BET)), ("raise", 2200), hand)
        self.assertEqual(self.new.get_action(state("7s2d", **BTN_VS_4BET))[0], "fold")

    def test_a_frequent_3bettor_gets_jammed_wider(self):
        loose = dict(CO_VS_3BET, opponent_stats={"three_bet_rate": 0.25, "sample_quality": 1.0})
        self.assertEqual(self.new.get_action(state("As5s", **CO_VS_3BET))[0], "fold")
        self.assertEqual(self.new.get_action(state("As5s", **loose)), ("raise", 3250))
        # A thin sample changes nothing.
        thin = dict(CO_VS_3BET, opponent_stats={"three_bet_rate": 0.25, "sample_quality": 0.2})
        self.assertEqual(self.new.get_action(state("As5s", **thin))[0], "fold")

    def test_a_rare_3bettor_is_read_as_value_only(self):
        # A 5% 3-bettor: with 30% of that range taken as bluffs the cutoff
        # jammed king-queen suited and called with ace-queen; read as value
        # only, both fold and the big pairs still go in.
        tight = dict(CO_VS_3BET, opponent_stats={"three_bet_rate": 0.05, "sample_quality": 1.0})
        for hand in ("KsQs", "AsQd"):
            self.assertEqual(self.new.get_action(state(hand, **tight))[0], "fold", hand)
        for hand in ("JsJd", "QsQd"):
            self.assertEqual(self.new.get_action(state(hand, **tight)), ("raise", 3250), hand)

    def test_rejam_range_widens_as_the_jam_gets_shorter(self):
        self.assertEqual(self.new.get_action(state("KsQs", **CO_VS_REJAM))[0], "call")
        self.assertEqual(self.new.get_action(state("KsJd", **CO_VS_REJAM))[0], "fold")
        short = dict(CO_VS_REJAM, pot_size=1400, call_amount=750, min_raise=750)  # a 10 BB shove
        self.assertEqual(self.new.get_action(state("KsJd", **short))[0], "call")

    def test_open_pots_and_open_jams_are_left_to_the_other_tools(self):
        srp = dict(CO_VS_3BET, preflop_spot_type="srp", current_bet=0, pot_size=400, call_amount=250, min_raise=150, active_players=5, opponent_position="UTG")
        open_jam = dict(CO_VS_REJAM, current_bet=0, call_amount=1500, pot_size=1650, stack_size=4000, active_players=4, opponent_position="UTG")
        for spot in (srp, open_jam):
            for hand in ("QsQd", "AsJd", "9s8s", "7s2d"):
                self.assertEqual(self.new.get_action(state(hand, **spot)), self.old.get_action(state(hand, **spot)), hand)


if __name__ == "__main__":
    unittest.main()


# 100 BB cash: the small blind opened to 3 BB, the big blind 3-bet to 11.1 BB.
SB_VS_BB_3BET = dict(
    pot_size=1410, stack_size=9700, call_amount=810, min_raise=810, active_players=2,
    preflop_spot_type="three_bet", current_bet=300, position="SB",
    opponent_position="BB", opponent_stack_size=8890, table_stacks=[10000] * 6,
)


class BlindVersusBlindThreeBetTests(unittest.TestCase):
    def test_width_scale_widens_the_big_blinds_3bet_range(self):
        # v23 read a BB 3-bet of a SB open as an 11% range: it folded KQs and
        # AJo and only called AK, where the solver continues and 4-bets AK.
        old, new = bot("conf_cash_reg_v23"), bot("conf_cash_reg_v24")
        for hand in ("KsQs", "KsJs", "AsJd"):
            self.assertEqual(old.get_action(state(hand, **SB_VS_BB_3BET))[0], "fold", hand)
            self.assertEqual(new.get_action(state(hand, **SB_VS_BB_3BET))[0], "call", hand)
        self.assertEqual(old.get_action(state("AsKd", **SB_VS_BB_3BET))[0], "call")
        self.assertEqual(new.get_action(state("AsKd", **SB_VS_BB_3BET))[0], "raise")
        self.assertEqual(new.get_action(state("7s2d", **SB_VS_BB_3BET))[0], "fold")
        # other matchups keep the old width
        other = dict(SB_VS_BB_3BET, position="CO", opponent_position="BTN")
        for hand in ("KsQs", "AsKd", "AsJd"):
            self.assertEqual(old.get_action(state(hand, **other)), new.get_action(state(hand, **other)), hand)
