from __future__ import annotations

import json
from pathlib import Path

from treys import Card

from engine.bot_factory import build_configurable_bots
from engine.bot_tools import playability_bonus

CONFIGS = Path(__file__).resolve().parents[1] / "bot_configs"


def bot(name: str):
    spec = json.loads((CONFIGS / f"{name}.json").read_text())
    bots, _ = build_configurable_bots({}, {}, extra_specs=[spec])
    return bots[0]


def state(hand: str, **spot):
    base = {
        "hole_cards": [Card.new(hand[:2]), Card.new(hand[2:])],
        "board_cards": [],
        "blinds": {"small": 50, "big": 100},
        "table_stacks": [10000] * 6,
    }
    base.update(spot)
    return base


# 100 BB: the button opened to 2.5 BB, the big blind 3-bet to 10 BB.
BTN_VS_BB_3BET = dict(
    pot_size=1300, stack_size=9750, call_amount=750, min_raise=750, active_players=2,
    preflop_spot_type="three_bet", current_bet=250, position="BTN",
    opponent_position="BB", opponent_stack_size=9000,
)
# The button opened to 2.5 BB; the big blind to act.
BB_VS_BTN = dict(
    pot_size=400, stack_size=9900, call_amount=150, min_raise=150, active_players=2,
    preflop_spot_type="srp", current_bet=100, position="BB", opponent_position="BTN",
    opponent_stats={"faced_three_bet_count": 40, "fold_to_three_bet_rate": 0.80},
)


def test_playability_bonus_rewards_suited_pairs_and_connectors():
    bonus = dict(suited=0.06, pair=0.06, connector=0.03)
    assert playability_bonus("JTs", **bonus) == 0.09
    assert playability_bonus("55", **bonus) == 0.06
    assert playability_bonus("J9s", **bonus) == 0.075
    assert playability_bonus("K7o", **bonus) == 0.0
    assert playability_bonus("A2s", **bonus) == 0.09  # the wheel connects


def test_suited_broadways_and_pairs_defend_a_three_bet_in_position():
    old, new = bot("conf_cash_reg_v6"), bot("conf_cash_reg_v7")
    for hand in ("JhTh", "QhJh", "5h5d"):
        assert new.get_action(state(hand, **BTN_VS_BB_3BET))[0] == "call", hand
    assert any(old.get_action(state(h, **BTN_VS_BB_3BET))[0] == "fold" for h in ("JhTh", "QhJh", "5h5d"))
    assert new.get_action(state("7h2d", **BTN_VS_BB_3BET))[0] == "fold"
