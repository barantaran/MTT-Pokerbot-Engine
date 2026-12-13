"""Cash-game table mechanics: heads-up blinds, odd chips, rake, seeded deals."""
import unittest

from treys import Card

from engine.cash_session import CashTableConfig, new_cash_table, play_cash_hand, position_labels, run
from engine.player_state import PlayerState
from engine.pot import PotManager
from engine.table import Table


class _ScriptedBot:
    def __init__(self, name, actions=()):
        self.name = name
        self.actions = list(actions)
        self.states = []

    def get_action(self, game_state):
        self.states.append(game_state)
        if self.actions:
            return self.actions.pop(0)
        return ("call", 0)


def _table(bots, stack=1000, button_after_move=0):
    table = Table(table_id=1)
    for bot in bots:
        table.add_player(PlayerState(bot, stack))
    table.button_idx = (button_after_move - 1) % len(bots)
    return table


class HeadsUpBlindsTests(unittest.TestCase):
    def test_button_posts_small_blind_acts_first_preflop_and_last_postflop(self):
        button, big = _ScriptedBot("BTN"), _ScriptedBot("BB")
        table = _table([button, big])

        _busted, events = table.play_hand({"small": 10, "big": 20})

        blinds = {e["blind"]: e["player"] for e in events if e["type"] == "post_blind"}
        self.assertEqual(blinds, {"small": "BTN", "big": "BB"})
        actions = [e for e in events if e["type"] == "action"]
        self.assertEqual(actions[0]["player"], "BTN")
        flop = [e for e in actions if e["street"] == "flop"]
        self.assertEqual(flop[0]["player"], "BB")
        start = next(e for e in events if e["type"] == "hand_start")
        self.assertEqual([p["position"] for p in start["players"]], ["BTN", "BB"])

    def test_three_handed_order_is_unchanged(self):
        bots = [_ScriptedBot(name) for name in ("BTN", "SB", "BB")]
        table = _table(bots)

        _busted, events = table.play_hand({"small": 10, "big": 20})

        blinds = {e["blind"]: e["player"] for e in events if e["type"] == "post_blind"}
        self.assertEqual(blinds, {"small": "SB", "big": "BB"})
        actions = [e for e in events if e["type"] == "action"]
        self.assertEqual(actions[0]["player"], "BTN")
        self.assertEqual([e for e in actions if e["street"] == "flop"][0]["player"], "SB")


class SplitPotTests(unittest.TestCase):
    def test_odd_chip_is_not_lost(self):
        bots = [_ScriptedBot(f"P{i}") for i in range(3)]
        table = _table(bots)
        players = table.players
        # A royal flush on board: the two live players tie.
        board = [Card.new(c) for c in ("As", "Ks", "Qs", "Js", "Ts")]
        players[0].hole_cards = [Card.new("2c"), Card.new("3d")]
        players[1].hole_cards = [Card.new("4c"), Card.new("5d")]
        players[2].hole_cards = [Card.new("6c"), Card.new("7d")]
        for player, bet in zip(players, (51, 51, 1)):
            player.stack -= bet
            player.total_bet = bet
        players[2].is_active = False
        before = sum(p.stack for p in players)

        table._showdown(board, PotManager(), deck=None, events=[])

        self.assertEqual(sum(p.stack for p in players) - before, 103)


class RakeTests(unittest.TestCase):
    def _rake(self, bets, flop_seen, pct=0.05, cap=0):
        bots = [_ScriptedBot(f"P{i}") for i in range(len(bets))]
        table = _table(bots)
        table.rake_pct, table.rake_cap = pct, cap
        for player, bet in zip(table.players, bets):
            player.total_bet = bet
        pots = PotManager()
        pots.collect_bets(table.players)
        events = []
        table._take_rake(pots, flop_seen, events)
        return sum(e["amount"] for e in events if e["type"] == "rake"), pots.get_total_amount()

    def test_no_flop_no_drop(self):
        self.assertEqual(self._rake([300, 300], flop_seen=False)[0], 0)

    def test_uncalled_excess_is_not_raked(self):
        rake, left = self._rake([1000, 400], flop_seen=True)
        self.assertEqual(rake, 40)  # 5% of the 800 that was called
        self.assertEqual(left, 1360)

    def test_cap(self):
        self.assertEqual(self._rake([1000, 1000], flop_seen=True, cap=30)[0], 30)

    def test_off_by_default(self):
        self.assertEqual(self._rake([1000, 1000], flop_seen=True, pct=0.0)[0], 0)


class CashHandTests(unittest.TestCase):
    def test_seeded_deal_gives_each_seat_the_same_cards_under_rotation(self):
        config = CashTableConfig(seats=6)
        bots = [_ScriptedBot(f"B{i}", [("fold", 0)] * 10) for i in range(6)]
        table = new_cash_table(config)
        seat_cards = []
        for rotation in range(2):
            seated = bots[rotation:] + bots[:rotation]
            nets, events = play_cash_hand(table, seated, config, deck_seed=42)
            by_name = {e["player"]: e["cards"] for e in events if e["type"] == "deal"}
            seat_cards.append([by_name[bot.name] for bot in seated])
            self.assertEqual(sum(nets), 0)
        self.assertEqual(seat_cards[0], seat_cards[1])

    def test_stacks_reset_and_state_says_cash(self):
        config = CashTableConfig(seats=6, stack_bb=100)
        bots = [_ScriptedBot(f"B{i}") for i in range(6)]
        table = new_cash_table(config)
        for _ in range(2):
            play_cash_hand(table, bots, config, deck_seed=7)
        state = bots[3].states[-1]
        self.assertEqual(state["game"], "cash")
        self.assertEqual(state["payouts"], {})
        start_stacks = [s["stack_size"] for b in bots for s in b.states[:1]]
        self.assertTrue(all(stack <= 10000 for stack in start_stacks))

    def test_position_labels(self):
        self.assertEqual(position_labels(6), ["BTN", "SB", "BB", "UTG", "HJ", "CO"])
        self.assertEqual(position_labels(2), ["BTN", "BB"])


class CashSessionTests(unittest.TestCase):
    def test_session_is_zero_sum_without_rake(self):
        summary = run({
            "deals": 6,
            "workers": 1,
            "seed_start": 11,
            "named_lineup": [{"bot": "call", "count": 3}, {"bot": "aggressive_no_equity", "count": 3}],
            "cash": {"seats": 6},
            "engine": {"equity_source": "constant"},
        })
        self.assertEqual(summary["hands"], 36)
        total = sum(row["bb_per_100"] * row["seats"] for row in summary["populations"].values())
        self.assertAlmostEqual(total, 0.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()


def test_preflop_allin_runout_counts_as_seeing_the_flop():
    """WTSD's numerator (showdowns) must be a subset of its denominator (flops seen)."""
    from engine.cash_session import _hand_flags

    events = [
        {"type": "hand_start", "players": [{"name": "a"}, {"name": "b"}, {"name": "c"}]},
        {"type": "action", "street": "preflop", "player": "c", "action": "fold"},
        {"type": "board", "street": "runout", "cards": ["2c"]},
        {"type": "showdown", "player": "a"},
        {"type": "showdown", "player": "b"},
        {"type": "award_pot", "player": "a", "amount": 400, "showdown": True},
    ]
    flags = _hand_flags(events)
    assert flags["a"] == {"saw_flop": True, "showdown": True, "won_showdown": True}
    assert flags["b"]["saw_flop"] and flags["b"]["showdown"] and not flags["b"]["won_showdown"]
    assert not flags["c"]["saw_flop"] and not flags["c"]["showdown"]


def test_ladder_placeholders_resolve_and_reject_same_population():
    import pytest
    from engine.cash_session import resolve_placeholders

    library = {
        "v1": {"name": "v1", "type": "configured_tournament_equity", "population": "reg_v1"},
        "v1_copy": {"name": "v1_copy", "type": "configured_tournament_equity", "population": "reg_v1"},
    }
    config = {
        "subject_bot": "v1",
        "baseline_bot": "tight_equity",
        "tables": [{"name": "duel", "named_lineup": [{"bot": "$SUBJECT", "count": 3}, {"bot": "$BASELINE", "count": 3}]}],
    }
    resolved = resolve_placeholders(config, library)
    assert [row["bot"] for row in resolved["tables"][0]["named_lineup"]] == ["v1", "tight_equity"]
    assert resolved["subject"] == "reg_v1"
    assert config["tables"][0]["named_lineup"][0]["bot"] == "$SUBJECT"  # input left untouched

    with pytest.raises(ValueError, match="same population"):
        resolve_placeholders({**config, "baseline_bot": "v1_copy"}, library)
    with pytest.raises(ValueError, match="no baseline_bot"):
        resolve_placeholders({**config, "baseline_bot": ""}, library)
