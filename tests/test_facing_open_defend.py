from __future__ import annotations

import json
import unittest
from pathlib import Path

from treys import Card

from engine.bot_factory import build_configurable_bots
from engine.open_charts import open_chart_equity, opener_seat

CONFIGS = Path(__file__).resolve().parents[1] / "bot_configs"
CHART = "conf_mtt_eq_playerrange_samplecurve_icm_reraise_steal_scarebluff_openchart"


def bot(name: str):
    spec = json.loads((CONFIGS / f"{name}.json").read_text())
    bots, _ = build_configurable_bots({}, {}, extra_specs=[spec])
    return bots[0]


def state(hand: str, *, position: str, opener: str, players: int, call: int, **overrides):
    """One open to 2.5 BB at a 9-player table, blinds 50/100, 40 BB deep."""

    base = {
        "hole_cards": [Card.new(hand[:2]), Card.new(hand[2:])],
        "board_cards": [],
        "pot_size": 400,
        "stack_size": 4000,
        "call_amount": call,
        "min_raise": 150,
        "active_players": players,
        "blinds": {"small": 50, "big": 100},
        "preflop_spot_type": "srp",
        "position": position,
        "opponent_position": opener,
        "table_stacks": [4000] * 9,
    }
    base.update(overrides)
    return base


CO_VS_UTG = dict(position="CO", opener="UTG", players=5, call=250)
BB_VS_BTN = dict(position="BB", opener="BTN", players=2, call=150)


class FacingOpenDefendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.chart = bot(CHART)
        cls.defend = bot(f"{CHART}_defend")

    def test_big_pairs_are_not_folded_to_an_early_open(self):
        # Without the tool the cutoff folds queens to an early open.
        self.assertEqual(self.chart.get_action(state("QsQc", **CO_VS_UTG))[0], "fold")
        for hand in ("QsQc", "JsJc"):
            self.assertEqual(self.defend.get_action(state(hand, **CO_VS_UTG))[0], "raise", hand)

    def test_reraise_is_three_times_the_open_in_position(self):
        # Open to 2.5 BB, re-raise to 7.5 BB: 5 BB on top of the call.
        self.assertEqual(self.defend.get_action(state("AsAd", **CO_VS_UTG)), ("raise", 500))

    def test_big_blind_folds_trash_heads_up(self):
        # Without the tool the big blind calls 92% of hands, 72o included.
        self.assertEqual(self.chart.get_action(state("7s2d", **BB_VS_BTN))[0], "call")
        self.assertEqual(self.defend.get_action(state("7s2d", **BB_VS_BTN)), ("fold", 0))
        self.assertEqual(self.defend.get_action(state("Js9s", **BB_VS_BTN)), ("call", 0))

    def test_the_openers_seat_sets_the_range(self):
        # KJo is ahead of a button open and behind an early one.
        self.assertEqual(self.defend.get_action(state("KsJd", **BB_VS_BTN))[0], "call")
        early = dict(BB_VS_BTN, opener="UTG")
        self.assertEqual(self.defend.get_action(state("KsJd", **early))[0], "fold")

    def test_short_stack_reraise_is_all_in(self):
        short = dict(stack_size=1200)
        self.assertEqual(self.defend.get_action(state("AsAd", **CO_VS_UTG, **short)), ("raise", 950))

    def test_an_open_jam_is_called_on_pot_odds(self):
        # A 15 BB jam from under the gun, three players behind the hero.
        # Without the tool every hand is folded, aces included.
        jam = dict(position="CO", opener="UTG", players=4, call=1500, pot_size=1650,
                   min_raise=1500, preflop_spot_type="all_in_pressure")
        self.assertEqual(self.chart.get_action(state("AsAd", **jam))[0], "fold")
        for hand in ("AsAd", "KsKd", "AsKd"):
            self.assertEqual(self.defend.get_action(state(hand, **jam)), ("call", 0), hand)
        self.assertEqual(self.defend.get_action(state("AsJd", **jam)), ("fold", 0))

    def test_a_rejam_over_the_heros_open_is_called_tighter(self):
        # The button's opening chart is wide, but a jam over the hero's raise
        # is not an open: KJo calls a button open-jam, not a button re-jam.
        open_jam = dict(position="BB", opener="BTN", players=2, call=1400, pot_size=1650,
                        min_raise=1400, preflop_spot_type="all_in_pressure", current_bet=100)
        rejam = dict(position="CO", opener="BTN", players=2, call=1250, pot_size=1900,
                     min_raise=1250, preflop_spot_type="all_in_pressure", current_bet=250)
        self.assertEqual(self.defend.get_action(state("KsJd", **open_jam))[0], "call")
        self.assertEqual(self.defend.get_action(state("KsJd", **rejam))[0], "fold")
        self.assertEqual(self.defend.get_action(state("AsKd", **rejam))[0], "call")

    def test_other_spots_are_left_alone(self):
        for spot in (
            dict(preflop_spot_type="three_bet", call=700, pot_size=1200),
            dict(preflop_spot_type="unknown", call=100, pot_size=250, opener=""),
            dict(board_cards=[Card.new(c) for c in ("Kd", "5c", "8c")], call=0),
        ):
            args = {**CO_VS_UTG, **spot}
            self.assertEqual(
                self.defend.get_action(state("QsQc", **args)),
                self.chart.get_action(state("QsQc", **args)),
                spot,
            )

    def test_opener_seat(self):
        nine = {"table_stacks": [1] * 9}
        six = {"table_stacks": [1] * 6}
        self.assertEqual(opener_seat({**nine, "opponent_position": "UTG"}), 8)
        self.assertEqual(opener_seat({**nine, "opponent_position": "CO"}), 3)
        # At 6 players the engine calls the first seat UTG: 5 players behind.
        self.assertEqual(opener_seat({**six, "opponent_position": "UTG"}), 5)
        self.assertEqual(opener_seat({**six, "opponent_position": "UTG_2"}), 3)
        self.assertEqual(opener_seat({"opponent_position": "BTN"}), 2)
        self.assertEqual(opener_seat({"opponent_position": "UTG", "opponent_seats_behind": 4}), 4)
        self.assertIsNone(opener_seat({"opponent_position": ""}))

    def test_equity_table_covers_every_hand_and_seat(self):
        table = open_chart_equity()
        self.assertEqual(sorted(table), [0, 1, 2, 3, 4, 5, 6, 7, 8])
        self.assertTrue(all(len(hands) == 169 for hands in table.values()))
        self.assertGreater(table[8]["AA"], 0.80)
        self.assertLess(table[8]["KQo"], table[2]["KQo"])


if __name__ == "__main__":
    unittest.main()
