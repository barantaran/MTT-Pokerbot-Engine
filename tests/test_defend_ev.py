from __future__ import annotations

import json
import unittest
from pathlib import Path

from treys import Card

from engine.bot_factory import build_configurable_bots

CONFIGS = Path(__file__).resolve().parents[1] / "bot_configs"
BASE = "conf_mtt_eq_playerrange_samplecurve_icm_reraise_steal_scarebluff_openchart_defend_limpev_vs3bet"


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
        "preflop_spot_type": "srp",
        "current_bet": 0,
        "stack_size": 4000,
        "min_raise": 150,
    }
    base.update(spot)
    return base


# Opens to 2.5 BB, 40 BB deep.
CO_VS_UTG = dict(pot_size=400, call_amount=250, active_players=5, position="CO", opponent_position="UTG")
BTN_VS_CO = dict(pot_size=400, call_amount=250, active_players=4, position="BTN", opponent_position="UTG_2")
BB_VS_BTN = dict(pot_size=400, call_amount=150, active_players=2, position="BB", opponent_position="BTN",
                 current_bet=100, stack_size=3900)
# UTG opened, one player called, the button to act.
SQUEEZE = dict(pot_size=650, call_amount=250, active_players=5, position="BTN", opponent_position="UTG")


def opener(fold_to_three_bet: float, faced: int = 10):
    return {"opponent_stats": {"faced_three_bet_count": faced, "fold_to_three_bet_rate": fold_to_three_bet}}


class DefendByEvTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = bot(BASE)
        cls.ev = bot(f"{BASE}_defendev")

    def assertActions(self, player, spot, expected):
        for hand, action in expected.items():
            self.assertEqual(player.get_action(state(hand, **spot))[0], action, hand)

    def test_ace_king_and_tens_reraise_instead_of_flatting(self):
        # The equity line (0.60) flats them: ace-king has 0.57 against an
        # early open. By EV the opener's folds make the re-raise worth more.
        self.assertActions(self.old, CO_VS_UTG, {"AsKs": "call", "TsTd": "call"})
        self.assertActions(self.ev, CO_VS_UTG, {"AsKs": "raise", "TsTd": "raise"})
        self.assertActions(self.old, BTN_VS_CO, {"AsKd": "call", "9s9d": "call"})
        self.assertActions(self.ev, BTN_VS_CO, {"AsKd": "raise", "9s9d": "raise"})

    def test_squeeze_counts_the_callers_money(self):
        self.assertActions(self.old, SQUEEZE, {"AsKd": "call", "TsTd": "call"})
        self.assertActions(self.ev, SQUEEZE, {"AsKd": "raise", "TsTd": "raise"})

    def test_against_an_opener_who_never_folds_only_value_reraises(self):
        never_folds = dict(BB_VS_BTN, **opener(0.02))
        self.assertActions(self.ev, BB_VS_BTN, {"As9s": "raise", "7s7d": "raise"})
        self.assertActions(self.ev, never_folds, {"As9s": "call", "7s7d": "call", "AsKd": "raise"})

    def test_against_an_opener_who_folds_a_lot_reraises_wider(self):
        self.assertActions(self.ev, BB_VS_BTN, {"7s2d": "fold", "Ts9s": "call"})
        folds_a_lot = dict(BB_VS_BTN, **opener(0.75, faced=40))
        self.assertActions(self.ev, folds_a_lot, {"7s2d": "raise", "Ts9s": "raise"})

    def test_a_short_sample_moves_the_read_only_part_way(self):
        # Ten faced 3-bets at 75% folds: shrunk toward the 50% default,
        # so the bot widens its 3-bets without re-raising any two cards.
        ten_hands = dict(BB_VS_BTN, **opener(0.75, faced=10))
        self.assertActions(self.ev, ten_hands, {"7s2d": "fold", "Ts9s": "raise"})
        self.assertActions(self.ev, dict(BB_VS_BTN, **opener(0.75, faced=1)), {"Ts9s": "call"})

    def test_a_table_that_rarely_folds_to_three_bets_gets_value_only(self):
        # The table read is the prior for an opener with no sample of their own.
        sticky_table = dict(BB_VS_BTN, table_stats={"faced_three_bet_count": 60, "fold_to_three_bet_rate": 0.10})
        self.assertActions(self.ev, sticky_table, {"7s7d": "call", "As9s": "call", "KsKd": "raise"})
        folding_table = dict(BB_VS_BTN, table_stats={"faced_three_bet_count": 60, "fold_to_three_bet_rate": 0.60})
        self.assertActions(self.ev, folding_table, {"KsJd": "raise", "7s7d": "raise"})

    def test_continuing_hands_are_kept_without_stats(self):
        # Without stats EV mode changes which continuing hands re-raise, not
        # how many continue.
        for spot in (CO_VS_UTG, BTN_VS_CO, BB_VS_BTN):
            for hand in ("7s2d", "Ts9s", "Kd9s", "5s5d"):
                old = self.old.get_action(state(hand, **spot))[0]
                new = self.ev.get_action(state(hand, **spot))[0]
                self.assertEqual(old == "fold", new == "fold", hand)


if __name__ == "__main__":
    unittest.main()


class PerSeatRaiseMarginTests(unittest.TestCase):
    def test_a_big_blind_margin_turns_close_reraises_into_calls_there_only(self):
        spec = json.loads((CONFIGS / f"{BASE}_defendev.json").read_text())
        spec["name"] = spec["name"] + "_bbmargin"
        for tool in spec["params"]["tools"]:
            if tool["type"] == "facing_open_defend":
                tool["raise_over_call_bb_by_position"] = {"BB": 5.0}
        bots, _ = build_configurable_bots({}, {}, extra_specs=[spec])
        margin = bots[0]
        plain = bot(f"{BASE}_defendev")
        self.assertEqual(plain.get_action(state("7s7d", **BB_VS_BTN))[0], "raise")
        self.assertEqual(margin.get_action(state("7s7d", **BB_VS_BTN))[0], "call")
        self.assertEqual(margin.get_action(state("TsTd", **CO_VS_UTG))[0], "raise")

    def test_value_hands_keep_reraising_above_the_equity_cutoff(self):
        spec = json.loads((CONFIGS / f"{BASE}_defendev.json").read_text())
        spec["name"] = spec["name"] + "_bbcutoff"
        for tool in spec["params"]["tools"]:
            if tool["type"] == "facing_open_defend":
                tool["raise_over_call_bb_by_position"] = {"BB": 5.0}
                tool["position_margin_below_equity"] = 0.55
        bots, _ = build_configurable_bots({}, {}, extra_specs=[spec])
        cutoff = bots[0]
        self.assertEqual(cutoff.get_action(state("7s7d", **BB_VS_BTN))[0], "call")
        self.assertEqual(cutoff.get_action(state("AsKd", **BB_VS_BTN))[0], "raise")
