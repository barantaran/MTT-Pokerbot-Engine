from __future__ import annotations

from typing import Any, Dict, Iterable, Set, Tuple


HandKey = Tuple[int, int, int]
PlayerHandKey = Tuple[int, int, int, str]


class _PlayerKeyedSet:
    """A set of (tournament, table, hand, player) keys that also counts keys
    per player, so one player's rate is O(1) instead of a scan of every hand
    the table has seen (the scan ran on every decision facing a raise)."""

    def __init__(self) -> None:
        self._keys: Set[PlayerHandKey] = set()
        self._per_player: Dict[str, int] = {}

    def add(self, key: PlayerHandKey) -> None:
        if key not in self._keys:
            self._keys.add(key)
            self._per_player[key[3]] = self._per_player.get(key[3], 0) + 1

    def count(self, player: str) -> int:
        return self._per_player.get(player, 0)

    def __contains__(self, key: object) -> bool:
        return key in self._keys

    def __len__(self) -> int:
        return len(self._keys)

    def __iter__(self):
        return iter(self._keys)


class TableStatsTracker:
    """Tracks public aggregate behavior for one table."""

    def __init__(self) -> None:
        self._player_hands = _PlayerKeyedSet()
        self._vpip_hands = _PlayerKeyedSet()
        self._pfr_hands = _PlayerKeyedSet()
        self._preflop_call_hands = _PlayerKeyedSet()
        self._three_bet_opportunity_hands = _PlayerKeyedSet()
        self._three_bet_hands = _PlayerKeyedSet()
        # Openers who faced a 3-bet, and those of them who folded to it.
        self._faced_three_bet_hands = _PlayerKeyedSet()
        self._folded_to_three_bet_hands = _PlayerKeyedSet()
        self._hands: Set[HandKey] = set()
        self._preflop_raise_count_by_hand: Dict[HandKey, int] = {}
        self._preflop_opener_by_hand: Dict[HandKey, str] = {}
        self._postflop_raise_count = 0
        self._postflop_call_count = 0
        self._action_total = 0
        # Per player, postflop decisions: unbet pots (check or bet) and pots
        # facing a bet (fold, call or raise). Counted per action, not per hand.
        self._postflop: Dict[str, Dict[str, int]] = {}
        self._postflop_by_street: Dict[Tuple[str, str], Dict[str, int]] = {}

    def observe_event(self, event: Dict[str, Any]) -> None:
        event_type = str(event.get("type", "") or "")
        if event_type == "hand_start":
            self.observe_hand_start(event)
        elif event_type == "action":
            self.observe_action(event)

    def observe_hand_start(self, event: Dict[str, Any]) -> None:
        hand_key = self._hand_key(event)
        self._hands.add(hand_key)
        for player in self._players_from_event(event):
            self._player_hands.add((*hand_key, player))

    def observe_action(self, event: Dict[str, Any]) -> None:
        hand_key = self._hand_key(event)
        player = str(event.get("player", "") or "")
        if not player:
            return

        player_hand_key = (*hand_key, player)
        action = str(event.get("action", "unknown") or "unknown")
        amount = int(event.get("amount", 0) or 0)
        if action == "call" and amount == 0:
            action = "check"
        street = str(event.get("street", "") or "")

        self._action_total += 1
        if street == "preflop":
            self._observe_preflop_action(event, hand_key, player, player_hand_key, action, amount)
        elif street in {"flop", "turn", "river"}:
            if action == "raise" and amount > 0:
                self._postflop_raise_count += 1
            elif action == "call" and amount > 0:
                self._postflop_call_count += 1
            self._observe_postflop_action(player, action, int(event.get("call_amount", 0) or 0), street)

    def _observe_postflop_action(self, player: str, action: str, call_amount: int, street: str = "") -> None:
        self._count_postflop_action(self._postflop, player, action, call_amount)
        if street:
            self._count_postflop_action(self._postflop_by_street, (player, street), action, call_amount)

    @staticmethod
    def _count_postflop_action(rows: Dict[Any, Dict[str, int]], key: Any, action: str, call_amount: int) -> None:
        row = rows.setdefault(
            key, {"unbet": 0, "bets": 0, "faced": 0, "folds": 0, "calls": 0, "raises": 0}
        )
        if call_amount <= 0:
            row["unbet"] += 1
            if action == "raise":
                row["bets"] += 1
            return
        row["faced"] += 1
        if action == "fold":
            row["folds"] += 1
        elif action == "call":
            row["calls"] += 1
        elif action == "raise":
            row["raises"] += 1

    def snapshot(self) -> Dict[str, float]:
        player_hands = len(self._player_hands)
        three_bet_opportunities = len(self._three_bet_opportunity_hands)
        postflop_calls = self._postflop_call_count

        return {
            "hands_observed": len(self._hands),
            "player_hands_observed": player_hands,
            "action_total": self._action_total,
            "vpip": self._rate(len(self._vpip_hands), player_hands),
            "pfr": self._rate(len(self._pfr_hands), player_hands),
            "preflop_call_rate": self._rate(len(self._preflop_call_hands), player_hands),
            "three_bet_rate": self._rate(len(self._three_bet_hands), three_bet_opportunities),
            "faced_three_bet_count": len(self._faced_three_bet_hands),
            "fold_to_three_bet_rate": self._rate(
                len(self._folded_to_three_bet_hands), len(self._faced_three_bet_hands)
            ),
            "postflop_aggression_factor": (
                float(self._postflop_raise_count) / postflop_calls
                if postflop_calls > 0
                else float(self._postflop_raise_count)
            ),
            "sample_quality": min(1.0, player_hands / 45.0),
        }

    def player_snapshot(self, player: str) -> Dict[str, float]:
        """Return public behavior rates for one observed player."""
        player = str(player or "")
        player_hands = self._player_hands.count(player)
        faced = self._faced_three_bet_hands.count(player)

        return {
            "hands_observed": player_hands,
            "player_hands_observed": player_hands,
            "action_total": self._action_total,
            "vpip": self._rate(self._vpip_hands.count(player), player_hands),
            "pfr": self._rate(self._pfr_hands.count(player), player_hands),
            "preflop_call_rate": self._rate(self._preflop_call_hands.count(player), player_hands),
            "three_bet_rate": self._rate(
                self._three_bet_hands.count(player),
                self._three_bet_opportunity_hands.count(player),
            ),
            "faced_three_bet_count": faced,
            "fold_to_three_bet_rate": self._rate(self._folded_to_three_bet_hands.count(player), faced),
            "sample_quality": min(1.0, player_hands / 15.0),
        }

    def postflop_snapshot(self, player: str) -> Dict[str, float]:
        """One player's postflop tendencies, with the counts behind each rate.

        bet_rate: bets when no one has bet yet on the street. continue_vs_bet:
        calls and raises when facing a bet; raise_vs_bet: raises alone.
        by_street: the same for each of flop, turn and river.
        """

        name = str(player or "")
        snapshot = self._postflop_rates(self._postflop.get(name, {}))
        snapshot["by_street"] = {
            street: self._postflop_rates(self._postflop_by_street.get((name, street), {}))
            for street in ("flop", "turn", "river")
        }
        return snapshot

    def _postflop_rates(self, row: Dict[str, int]) -> Dict[str, Any]:
        unbet = int(row.get("unbet", 0))
        faced = int(row.get("faced", 0))
        return {
            "unbet_decisions": unbet,
            "faced_bets": faced,
            "bet_rate": self._rate(int(row.get("bets", 0)), unbet),
            "continue_vs_bet": self._rate(int(row.get("calls", 0)) + int(row.get("raises", 0)), faced),
            "raise_vs_bet": self._rate(int(row.get("raises", 0)), faced),
        }

    def _observe_preflop_action(
        self,
        event: Dict[str, Any],
        hand_key: HandKey,
        player: str,
        player_hand_key: PlayerHandKey,
        action: str,
        amount: int,
    ) -> None:
        if action in {"call", "raise"} and amount > 0:
            self._vpip_hands.add(player_hand_key)
            if action == "raise":
                self._pfr_hands.add(player_hand_key)
            elif action == "call":
                self._preflop_call_hands.add(player_hand_key)

        raise_count_before = int(self._preflop_raise_count_by_hand.get(hand_key, 0))
        opener = self._preflop_opener_by_hand.get(hand_key)
        call_amount = int(event.get("call_amount", 0) or 0)
        if raise_count_before == 1 and call_amount > 0 and player != opener:
            self._three_bet_opportunity_hands.add(player_hand_key)
        if (
            raise_count_before == 2
            and player == opener
            and call_amount > 0
            and player_hand_key not in self._faced_three_bet_hands
        ):
            self._faced_three_bet_hands.add(player_hand_key)
            if action == "fold":
                self._folded_to_three_bet_hands.add(player_hand_key)
        if action == "raise" and amount > 0:
            if raise_count_before == 0:
                self._preflop_opener_by_hand[hand_key] = player
            elif raise_count_before == 1:
                self._three_bet_hands.add(player_hand_key)
            self._preflop_raise_count_by_hand[hand_key] = raise_count_before + 1

    def _hand_key(self, event: Dict[str, Any]) -> HandKey:
        return (
            int(event.get("tournament_id", 0) or 0),
            int(event.get("table_id", 0) or 0),
            int(event.get("hand_id", 0) or 0),
        )

    def _players_from_event(self, event: Dict[str, Any]) -> Iterable[str]:
        for player in event.get("players", []) or []:
            if isinstance(player, dict):
                name = str(player.get("name", "") or "")
            else:
                name = str(player or "")
            if name:
                yield name

    def _rate(self, numerator: int, denominator: int) -> float:
        return float(numerator) / denominator if denominator > 0 else 0.0
