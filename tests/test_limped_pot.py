from __future__ import annotations

import json
import unittest
from pathlib import Path

from treys import Card

from engine.bot_factory import build_configurable_bots
from engine.open_charts import DEFAULT_OPEN_CHARTS, LIMP_SEAT, expand_charts, limp_range, open_chart_equity

CONFIGS = Path(__file__).resolve().parents[1] / "bot_configs"
DEFEND = "conf_mtt_eq_playerrange_samplecurve_icm_reraise_steal_scarebluff_openchart_defend"


def bot(name: str):
    spec = json.loads((CONFIGS / f"{name}.json").read_text())
    bots, _ = build_configurable_bots({}, {}, extra_specs=[spec])
    return bots[0]


def state(hand: str, **overrides):
    """One limper, hero on the button, blinds 50/100, 40 BB deep."""

    base = {
        "hole_cards": [Card.new(hand[:2]), Card.new(hand[2:])],
        "board_cards": [],
        "pot_size": 250,
        "stack_size": 4000,
        "call_amount": 100,
        "min_raise": 100,
        "active_players": 4,
        "blinds": {"small": 50, "big": 100},
        "preflop_spot_type": "limped",
        "position": "BTN",
        "table_stacks": [4000] * 9,
    }
    base.update(overrides)
    return base


class LimpedPotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old = bot(DEFEND)
        cls.new = bot(f"{DEFEND}_limp")

    def test_strong_hands_raise_a_limper(self):
        # Without the tool ace-king and ace-queen limp behind.
        for hand in ("AsKd", "AsQs"):
            self.assertEqual(self.old.get_action(state(hand))[0], "call", hand)
            # To 3.2 BB: the 2.2 BB button open plus the limp.
            self.assertEqual(self.new.get_action(state(hand)), ("raise", 220), hand)

    def test_medium_hands_limp_behind_and_trash_folds(self):
        self.assertEqual(self.new.get_action(state("JsTs")), ("call", 0))
        self.assertEqual(self.new.get_action(state("7s2d")), ("fold", 0))

    def test_players_behind_tighten_the_raise(self):
        # K9s raises a limper from the button, not with four players behind.
        self.assertEqual(self.new.get_action(state("Ks9s"))[0], "raise")
        early = dict(position="HJ", active_players=6)
        self.assertNotEqual(self.new.get_action(state("Ks9s", **early))[0], "raise")

    def test_big_blind_raises_or_checks(self):
        option = dict(position="BB", call_amount=0, pot_size=350, active_players=3)
        self.assertEqual(self.new.get_action(state("AsKd", **option))[0], "raise")
        self.assertEqual(self.new.get_action(state("7s2d", **option)), ("call", 0))

    def test_raise_size_follows_the_limped_money(self):
        two = dict(pot_size=350, active_players=5)
        self.assertEqual(self.new.get_action(state("AsAd", **two)), ("raise", 320))
        completed = dict(position="BB", call_amount=0, pot_size=200, active_players=2)
        self.assertEqual(self.new.get_action(state("AsAd", **completed)), ("raise", 279))

    def test_short_stack_raise_is_all_in(self):
        self.assertEqual(self.new.get_action(state("AsAd", stack_size=900)), ("raise", 800))

    def test_ev_raise_goes_bigger_against_a_table_of_callers(self):
        ev = bot(f"{DEFEND}_limpev")
        callers = {"sample_quality": 1.0, "vpip": 0.16, "pfr": 0.06, "preflop_call_rate": 0.11}
        raisers = {"sample_quality": 1.0, "vpip": 0.22, "pfr": 0.18, "preflop_call_rate": 0.05}
        # No sample or a table of raisers: the open size plus the limp.
        self.assertEqual(ev.get_action(state("AsAd")), ("raise", 220))
        self.assertEqual(ev.get_action(state("AsAd", table_stats=raisers)), ("raise", 220))
        # Callers do not fold: twice the limped money on top of the open.
        self.assertEqual(ev.get_action(state("AsAd", table_stats=callers)), ("raise", 320))
        self.assertEqual(ev.get_action(state("7s2d", table_stats=callers)), ("fold", 0))

    def test_other_spots_are_left_alone(self):
        for spot in (
            dict(preflop_spot_type="srp", call_amount=250, pot_size=400, opponent_position="UTG"),
            dict(preflop_spot_type="unknown"),
            dict(board_cards=[Card.new(c) for c in ("Kd", "5c", "8c")], call_amount=0),
        ):
            self.assertEqual(self.new.get_action(state("QsQc", **spot)), self.old.get_action(state("QsQc", **spot)), spot)

    def test_limp_range_is_the_button_hands_too_weak_for_the_lojack(self):
        charts = expand_charts(DEFAULT_OPEN_CHARTS)
        self.assertIn("K5s", limp_range())
        self.assertNotIn("AKs", limp_range())
        self.assertTrue(limp_range() <= charts[2])
        self.assertEqual(len(open_chart_equity()[LIMP_SEAT]), 169)


if __name__ == "__main__":
    unittest.main()
