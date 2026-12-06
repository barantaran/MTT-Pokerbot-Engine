from __future__ import annotations

import json
import unittest
from pathlib import Path

from treys import Card

from engine.bot_factory import build_configurable_bots
from engine.open_charts import DEFAULT_OPEN_CHARTS, chart_seat, combos, expand_charts, expand_range

CONFIGS = Path(__file__).resolve().parents[1] / "bot_configs"
CHAMPION = "conf_mtt_eq_playerrange_samplecurve_icm_reraise_steal_scarebluff"


def bot(name: str):
    spec = json.loads((CONFIGS / f"{name}.json").read_text())
    bots, _ = build_configurable_bots({}, {}, extra_specs=[spec])
    return bots[0]


def state(hand: str, players: int, **overrides):
    """An unopened pot: blinds 50/100, hero owes the big blind, 100 BB deep."""

    base = {
        "hole_cards": [Card.new(hand[:2]), Card.new(hand[2:])],
        "board_cards": [],
        "pot_size": 250,
        "stack_size": 10000,
        "call_amount": 100,
        "min_raise": 100,
        "active_players": players,
        "blinds": {"small": 50, "big": 100},
        "preflop_spot_type": "unknown",
        "position": "UTG",
    }
    base.update(overrides)
    return base


class FirstInOpenChartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.champion = bot(CHAMPION)
        cls.chart = bot(f"{CHAMPION}_openchart")

    def test_premiums_open_under_the_gun_at_a_full_table(self):
        # The champion folds all four: equity against 8 random callers never
        # reaches its raise line.
        for hand in ("AsAd", "QsQc", "AhKh", "AsKd"):
            self.assertEqual(self.champion.get_action(state(hand, 9))[0], "fold", hand)
            # Raise by 1.5 BB on top of the 1 BB call: an open to 2.5 BB.
            self.assertEqual(self.chart.get_action(state(hand, 9)), ("raise", 150), hand)

    def test_trash_folds(self):
        self.assertEqual(self.chart.get_action(state("7s2d", 9)), ("fold", 0))

    def test_the_seat_is_the_number_of_players_behind(self):
        # K8o is a button open (2 behind), not an early one, whatever the label.
        self.assertEqual(self.chart.get_action(state("Ks8d", 3))[0], "raise")
        self.assertEqual(self.chart.get_action(state("Ks8d", 9))[0], "fold")
        # 4 players left at a 6-player table is the cutoff: A8o opens there only.
        self.assertEqual(self.chart.get_action(state("As8d", 4, position="UTG_2"))[0], "raise")
        self.assertEqual(self.chart.get_action(state("As8d", 5, position="UTG_2"))[0], "fold")

    def test_a_raised_pot_is_left_to_the_champion(self):
        for hand in ("AsAd", "Ks8d", "7s2d"):
            spot = dict(preflop_spot_type="srp", call_amount=250, pot_size=500)
            self.assertEqual(
                self.chart.get_action(state(hand, 3, **spot)),
                self.champion.get_action(state(hand, 3, **spot)),
                hand,
            )

    def test_postflop_is_left_to_the_champion(self):
        board = [Card.new(card) for card in ("Kd", "5c", "8c")]
        spot = dict(board_cards=board, call_amount=0)
        self.assertEqual(
            self.chart.get_action(state("AsAd", 3, **spot)),
            self.champion.get_action(state("AsAd", 3, **spot)),
        )

    def test_short_stack_moves_all_in_with_a_chart_hand(self):
        short = dict(stack_size=800)
        self.assertEqual(self.champion.get_action(state("AsAd", 9, **short))[0], "fold")
        self.assertEqual(self.chart.get_action(state("AsAd", 9, **short)), ("raise", 700))
        self.assertEqual(self.chart.get_action(state("7s2d", 9, **short)), ("fold", 0))

    def test_payout_pressure_tightens_the_seat(self):
        self.assertEqual(chart_seat(2), 2)
        self.assertEqual(chart_seat(2, 2), 3)
        self.assertEqual(chart_seat(8, 3), 8)

    def test_ranges_widen_towards_the_button(self):
        charts = expand_charts(DEFAULT_OPEN_CHARTS)
        share = {seat: combos(hands) / 1326 for seat, hands in charts.items()}
        self.assertEqual(sorted(share, key=share.get), [8, 7, 6, 5, 4, 3, 1, 2])
        self.assertAlmostEqual(share[8], 0.12, delta=0.02)
        self.assertAlmostEqual(share[2], 0.45, delta=0.03)

    def test_range_text(self):
        self.assertEqual(expand_range("QQ+, AQs+, KQo"), {"QQ", "KK", "AA", "AQs", "AKs", "KQo"})
        with self.assertRaises(ValueError):
            expand_range("AKx")


if __name__ == "__main__":
    unittest.main()
