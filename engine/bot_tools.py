from __future__ import annotations

import inspect
from functools import lru_cache
from dataclasses import dataclass, replace
from typing import Any, Dict, Iterable, Mapping, Optional, Protocol

from engine.icm import calculate_exact_icm
from engine.open_charts import (
    DEFAULT_OPEN_CHARTS,
    LIMP_SEAT,
    chart_seat,
    combos,
    expand_charts,
    expand_range,
    hand_key,
    open_chart_equity,
    opener_seat,
    top_range_equity,
)

try:
    from treys import Card
except ImportError:  # pragma: no cover - treys is a runtime dependency, but keep config tooling importable.
    Card = None


@dataclass(frozen=True)
class DecisionContext:
    equity: float
    required_equity: float
    call_margin: float
    raise_threshold: float
    jam_threshold: float
    street: int
    active_players: int
    stack_bb: float
    spot_type: str
    position: str
    call_amount: int
    stack_size: int
    min_raise: int
    big_blind: int
    payout_pressure: float
    open_size: int
    pot_size: int
    max_raise_extra: int
    forced_action: tuple[str, int] | None = None
    tool_event: Dict[str, Any] | None = None
    tool_events: tuple = ()

    def with_raise_threshold(self, value: float) -> "DecisionContext":
        return replace(self, raise_threshold=max(0.36, min(0.90, float(value))))

    def with_call_margin(self, value: float) -> "DecisionContext":
        return replace(self, call_margin=max(-0.02, min(0.25, float(value))))

    def with_jam_threshold(self, value: float) -> "DecisionContext":
        return replace(self, jam_threshold=max(0.45, min(0.94, float(value))))

    def with_payout_pressure(self, value: float) -> "DecisionContext":
        return replace(self, payout_pressure=max(0.0, min(1.0, float(value))))

    def with_forced_action(self, action: str, amount: int = 0) -> "DecisionContext":
        return replace(self, forced_action=(str(action), max(0, int(amount))))

    def with_tool_event(self, event: Mapping[str, Any]) -> "DecisionContext":
        payload = dict(event)
        return replace(self, tool_event=payload, tool_events=self.tool_events + (payload,))


class BotTool(Protocol):
    name: str
    priority: int

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        ...


def derive_avg_table_stack(game_state: Mapping[str, Any]) -> float:
    """Mean positive stack at the table, from ``table_stacks``. 0.0 if unknown."""
    table_stacks = game_state.get("table_stacks")
    if not isinstance(table_stacks, list) or not table_stacks:
        return 0.0
    stacks = []
    for raw_stack in table_stacks:
        try:
            stack = float(raw_stack)
        except (TypeError, ValueError):
            continue
        if stack > 0:
            stacks.append(stack)
    return sum(stacks) / len(stacks) if stacks else 0.0


def derive_itm_distance(game_state: Mapping[str, Any]) -> float:
    """Normalized distance to the money: 0.0 at ITM, 1.0 at full field or unknown."""
    paid_places = int(game_state.get("paid_places", 0) or 0)
    if paid_places <= 0:
        return 1.0
    players_left = int(game_state.get("players_left", 0) or 0)
    starting_field = int(game_state.get("starting_field", 0) or 0)
    return max(0.0, (players_left - paid_places) / max(1, starting_field - paid_places))


def derive_next_prize_gain_pct(game_state: Mapping[str, Any]) -> float:
    """Prize-share gain of the next bustout, from ``payouts`` keyed by finish place."""
    players_left = int(game_state.get("players_left", 0) or 0)
    if players_left <= 1:
        return 0.0
    payouts = game_state.get("payouts")
    if not isinstance(payouts, dict):
        return 0.0
    current_prize = float(payouts.get(players_left, 0.0) or 0.0)
    next_prize = float(payouts.get(players_left - 1, 0.0) or 0.0)
    return max(0.0, next_prize - current_prize)


class ICMPressureTool:
    name = "icm_pressure"

    def __init__(
        self,
        *,
        priority: int = 20,
        enabled: bool = True,
        strength: float = 1.0,
        exact_when_available: bool = True,
        call_margin_weight: float = 0.10,
        raise_threshold_weight: float = 0.08,
        jam_threshold_weight: float = 0.12,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.strength = max(0.0, float(strength))
        self.exact_when_available = bool(exact_when_available)
        self.call_margin_weight = max(0.0, float(call_margin_weight))
        self.raise_threshold_weight = max(0.0, float(raise_threshold_weight))
        self.jam_threshold_weight = max(0.0, float(jam_threshold_weight))

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled or self.strength <= 0:
            return context
        pressure = self._pressure(game_state)
        if pressure <= 0:
            return context
        context = context.with_payout_pressure(max(context.payout_pressure, pressure))
        context = context.with_call_margin(context.call_margin + pressure * self.call_margin_weight)
        context = context.with_raise_threshold(context.raise_threshold + pressure * self.raise_threshold_weight)
        return context.with_jam_threshold(context.jam_threshold + pressure * self.jam_threshold_weight)

    def _pressure(self, game_state: Mapping[str, Any]) -> float:
        if self.exact_when_available:
            exact_pressure = self._exact_icm_pressure(game_state)
            if exact_pressure is not None:
                return min(1.0, exact_pressure * self.strength)
        return min(1.0, self._fallback_icm_pressure(game_state) * self.strength)

    def _exact_icm_pressure(self, game_state: Mapping[str, Any]) -> float | None:
        table_stacks = game_state.get("table_stacks")
        payouts = game_state.get("payouts")
        hero_index = game_state.get("hero_table_index")
        players_left = int(game_state.get("players_left", 0) or 0)
        if not isinstance(table_stacks, list) or not table_stacks:
            return None
        if players_left != len(table_stacks):
            return None
        if hero_index is None:
            return None

        try:
            hero_index = int(hero_index)
            stacks = [float(stack) for stack in table_stacks]
            payout_values = self._payout_values(payouts)
            hero_stack = max(0.0, float(game_state.get("stack_size", 0) or 0.0))
        except (TypeError, ValueError):
            return None
        if hero_index < 0 or hero_index >= len(stacks) or hero_stack <= 0 or not payout_values:
            return None

        total_chips = sum(stacks)
        if total_chips <= 0:
            return None

        try:
            current_icm = calculate_exact_icm(stacks, payout_values)[hero_index]
            loss_stacks = list(stacks)
            loss_stacks[hero_index] = 0.0
            loss_icm = calculate_exact_icm(loss_stacks, payout_values)[hero_index]
            gain_stacks = list(stacks)
            gain_stacks[hero_index] += min(hero_stack, max(1.0, total_chips * 0.05))
            gain_icm = calculate_exact_icm(gain_stacks, payout_values)[hero_index]
        except ValueError:
            return None

        downside = max(0.0, current_icm - loss_icm)
        upside = max(0.0, gain_icm - current_icm)
        if downside <= 0:
            return 0.0

        bubble_bonus = self._heuristic_payout_pressure(game_state) * 0.30
        asymmetry = downside / max(downside + upside, 1e-9)
        return max(0.0, min(1.0, (asymmetry - 0.50) * 1.45 + bubble_bonus))

    def _payout_values(self, payouts: Any) -> list[float]:
        if isinstance(payouts, dict):
            return [float(value) for _place, value in sorted(payouts.items(), key=lambda item: int(item[0]))]
        if isinstance(payouts, list):
            return [float(value) for value in payouts]
        return []

    def _fallback_icm_pressure(self, game_state: Mapping[str, Any]) -> float:
        heuristic = self._heuristic_payout_pressure(game_state)
        itm_distance = max(0.0, min(1.0, derive_itm_distance(game_state)))
        players_left = int(game_state.get("players_left", 0) or 0)
        paid_places = int(game_state.get("paid_places", 0) or 0)

        pressure = heuristic
        if paid_places > 0 and players_left > paid_places:
            pressure += max(0.0, 1.0 - itm_distance) * 0.20
        return max(0.0, min(1.0, pressure))

    def _heuristic_payout_pressure(self, game_state: Mapping[str, Any]) -> float:
        next_prize_gain = max(0.0, derive_next_prize_gain_pct(game_state))
        players_left = int(game_state.get("players_left", 0) or 0)
        paid_places = int(game_state.get("paid_places", 0) or 0)
        if paid_places <= 0 or players_left <= 0:
            return min(1.0, next_prize_gain * 4.0)
        bubble_pressure = 1.0 if paid_places < players_left <= paid_places + 2 else 0.0
        final_table_pressure = 0.5 if players_left <= 10 else 0.0
        return min(1.0, bubble_pressure + final_table_pressure + next_prize_gain * 4.0)


class PreflopReraiseTightnessTool:
    name = "preflop_reraise_tightness"

    def __init__(self, *, priority: int = 30, enabled: bool = True, tightness: float = 0.08):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.tightness = max(0.0, float(tightness))

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled:
            return context
        if context.street == 0 and context.call_amount > 0 and context.spot_type in {"srp", "single_raised"}:
            return context.with_raise_threshold(context.raise_threshold + self.tightness)
        return context


class TableAdaptationTool:
    name = "table_adaptation"

    def __init__(
        self,
        *,
        priority: int = 35,
        enabled: bool = True,
        sample_quality_min: float = 0.50,
        loose_passive_vpip: float = 0.44,
        loose_passive_pfr: float = 0.14,
        aggressive_pfr: float = 0.32,
        aggressive_three_bet_rate: float = 0.22,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.sample_quality_min = max(0.0, min(1.0, float(sample_quality_min)))
        self.loose_passive_vpip = max(0.0, min(1.0, float(loose_passive_vpip)))
        self.loose_passive_pfr = max(0.0, min(1.0, float(loose_passive_pfr)))
        self.aggressive_pfr = max(0.0, min(1.0, float(aggressive_pfr)))
        self.aggressive_three_bet_rate = max(0.0, min(1.0, float(aggressive_three_bet_rate)))

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled:
            return context
        stats = self._table_stats(game_state)
        if not stats:
            return context

        quality = stats["sample_quality"]
        pressure_spot = context.spot_type in {
            "srp",
            "single_raised",
            "three_bet",
            "3bet",
            "four_bet",
            "4bet",
            "all_in_pressure",
        }
        loose_passive_score = max(0.0, stats["vpip"] - 0.42) * max(0.0, 0.16 - stats["pfr"])
        aggressive_score = max(0.0, stats["three_bet_rate"] - 0.20)
        loose_passive = stats["vpip"] >= self.loose_passive_vpip and stats["pfr"] <= self.loose_passive_pfr
        aggressive = stats["three_bet_rate"] >= self.aggressive_three_bet_rate or stats["pfr"] >= self.aggressive_pfr

        margin = context.call_margin - min(0.010, loose_passive_score * 0.20) * quality
        if pressure_spot:
            margin += min(0.020, aggressive_score * 0.20) * quality
        if context.street == 0 and context.position in {"BTN", "CO", "BB"} and loose_passive:
            margin -= 0.004 * quality

        threshold = context.raise_threshold
        if loose_passive:
            threshold -= 0.010 * quality
        if context.street == 0 and context.call_amount > 0 and aggressive:
            threshold += 0.030 * quality

        return context.with_call_margin(margin).with_raise_threshold(threshold)

    def _table_stats(self, game_state: Mapping[str, Any]) -> Dict[str, float] | None:
        stats = game_state.get("table_stats")
        if not isinstance(stats, dict):
            return None
        try:
            quality = max(0.0, min(1.0, float(stats.get("sample_quality", 0.0) or 0.0)))
            if quality < self.sample_quality_min:
                return None
            return {
                "sample_quality": quality,
                "vpip": max(0.0, min(1.0, float(stats.get("vpip", 0.0) or 0.0))),
                "pfr": max(0.0, min(1.0, float(stats.get("pfr", 0.0) or 0.0))),
                "three_bet_rate": max(0.0, min(1.0, float(stats.get("three_bet_rate", 0.0) or 0.0))),
            }
        except (TypeError, ValueError):
            return None


class ButtonStealTool:
    name = "button_steal"

    def __init__(
        self,
        *,
        priority: int = 40,
        enabled: bool = True,
        sample_quality_min: float = 0.50,
        max_vpip: float = 0.30,
        max_pfr: float = 0.16,
        max_three_bet_rate: float = 0.08,
        base_discount: float = 0.018,
        tightness_multiplier: float = 0.12,
        max_discount: float = 0.040,
        max_open_stack_fraction: float = 0.14,
        max_active_players: int = 4,
        min_stack_bb: float = 16.0,
        max_payout_pressure: float = 0.45,
        requires_table_sample: bool = True,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.sample_quality_min = max(0.0, min(1.0, float(sample_quality_min)))
        self.max_vpip = max(0.0, min(1.0, float(max_vpip)))
        self.max_pfr = max(0.0, min(1.0, float(max_pfr)))
        self.max_three_bet_rate = max(0.0, min(1.0, float(max_three_bet_rate)))
        self.base_discount = max(0.0, float(base_discount))
        self.tightness_multiplier = max(0.0, float(tightness_multiplier))
        self.max_discount = max(0.0, float(max_discount))
        self.max_open_stack_fraction = max(0.0, float(max_open_stack_fraction))
        self.max_active_players = int(max_active_players)
        self.min_stack_bb = max(0.0, float(min_stack_bb))
        self.max_payout_pressure = max(0.0, float(max_payout_pressure))
        self.requires_table_sample = bool(requires_table_sample)

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled or not self._is_structural_steal_spot(context):
            return context

        stats = self._table_stats(game_state)
        if self.requires_table_sample and not stats:
            return context
        if stats and (
            stats["vpip"] > self.max_vpip
            or stats["pfr"] > self.max_pfr
            or stats["three_bet_rate"] > self.max_three_bet_rate
        ):
            return context

        tightness = 0.0
        quality = 1.0
        if stats:
            quality = stats["sample_quality"]
            tightness = max(0.0, self.max_vpip - stats["vpip"]) + max(0.0, self.max_pfr - stats["pfr"])
        discount = min(self.max_discount, self.base_discount + tightness * self.tightness_multiplier) * quality
        return context.with_raise_threshold(context.raise_threshold - discount)

    def _is_structural_steal_spot(self, context: DecisionContext) -> bool:
        if context.street != 0 or context.position != "BTN":
            return False
        if context.call_amount != 0:
            return False
        if context.spot_type not in {"unknown", "limped"}:
            return False
        if context.active_players > self.max_active_players:
            return False
        if context.stack_bb < self.min_stack_bb:
            return False
        if context.payout_pressure > self.max_payout_pressure:
            return False
        if context.stack_size <= 0 or context.open_size <= 0:
            return False
        return context.open_size / float(context.stack_size) <= self.max_open_stack_fraction

    def _table_stats(self, game_state: Mapping[str, Any]) -> Dict[str, float] | None:
        stats = game_state.get("table_stats")
        if not isinstance(stats, dict):
            return None
        try:
            quality = max(0.0, min(1.0, float(stats.get("sample_quality", 0.0) or 0.0)))
            if quality < self.sample_quality_min:
                return None
            return {
                "sample_quality": quality,
                "vpip": max(0.0, min(1.0, float(stats.get("vpip", 0.0) or 0.0))),
                "pfr": max(0.0, min(1.0, float(stats.get("pfr", 0.0) or 0.0))),
                "three_bet_rate": max(0.0, min(1.0, float(stats.get("three_bet_rate", 0.0) or 0.0))),
            }
        except (TypeError, ValueError):
            return None


class EndgameConversionTool:
    name = "endgame_conversion"

    def __init__(
        self,
        *,
        priority: int = 45,
        enabled: bool = True,
        final_table_players: int = 9,
        top3_players: int = 3,
        min_stack_bb: float = 18.0,
        big_stack_avg_multiplier: float = 1.10,
        cover_fraction_min: float = 0.50,
        raise_discount: float = 0.018,
        jam_discount: float = 0.018,
        call_margin_discount: float = 0.004,
        top3_multiplier: float = 1.60,
        heads_up_multiplier: float = 2.00,
        protect_bubble: bool = True,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.final_table_players = max(2, int(final_table_players))
        self.top3_players = max(2, int(top3_players))
        self.min_stack_bb = max(0.0, float(min_stack_bb))
        self.big_stack_avg_multiplier = max(0.0, float(big_stack_avg_multiplier))
        self.cover_fraction_min = max(0.0, min(1.0, float(cover_fraction_min)))
        self.raise_discount = max(0.0, float(raise_discount))
        self.jam_discount = max(0.0, float(jam_discount))
        self.call_margin_discount = max(0.0, float(call_margin_discount))
        self.top3_multiplier = max(0.0, float(top3_multiplier))
        self.heads_up_multiplier = max(0.0, float(heads_up_multiplier))
        self.protect_bubble = bool(protect_bubble)

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled:
            return context
        multiplier = self._conversion_multiplier(context, game_state)
        if multiplier <= 0:
            return context
        return (
            context.with_call_margin(context.call_margin - self.call_margin_discount * multiplier)
            .with_raise_threshold(context.raise_threshold - self.raise_discount * multiplier)
            .with_jam_threshold(context.jam_threshold - self.jam_discount * multiplier)
        )

    def _conversion_multiplier(self, context: DecisionContext, game_state: Mapping[str, Any]) -> float:
        players_left = self._int(game_state.get("players_left"))
        paid_places = self._int(game_state.get("paid_places"))
        if players_left <= 0 or players_left > self.final_table_players:
            return 0.0
        if self.protect_bubble and paid_places > 0 and paid_places < players_left <= paid_places + 2:
            return 0.0
        if context.stack_bb < self.min_stack_bb:
            return 0.0
        if not self._has_stack_leverage(context, game_state):
            return 0.0

        if players_left <= 2:
            return self.heads_up_multiplier
        if players_left <= self.top3_players:
            return self.top3_multiplier
        return 1.0

    def _has_stack_leverage(self, context: DecisionContext, game_state: Mapping[str, Any]) -> bool:
        if self._cover_fraction(context, game_state) >= self.cover_fraction_min:
            return True
        avg_stack = derive_avg_table_stack(game_state)
        if avg_stack <= 0:
            return False
        return context.stack_size >= avg_stack * self.big_stack_avg_multiplier

    def _cover_fraction(self, context: DecisionContext, game_state: Mapping[str, Any]) -> float:
        table_stacks = game_state.get("table_stacks")
        if not isinstance(table_stacks, list) or len(table_stacks) <= 1:
            return 0.0
        hero_index = self._int(game_state.get("hero_table_index"), default=-1)
        covered = 0
        opponents = 0
        for index, raw_stack in enumerate(table_stacks):
            if index == hero_index:
                continue
            stack = self._float(raw_stack)
            if stack <= 0:
                continue
            opponents += 1
            if context.stack_size >= stack:
                covered += 1
        if opponents <= 0:
            return 0.0
        return covered / float(opponents)

    def _int(self, value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _float(self, value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0


class ContinuationPressureTool:
    name = "cbet_pressure"

    def __init__(
        self,
        *,
        priority: int = 46,
        enabled: bool = True,
        sample_quality_min: float = 0.50,
        min_equity: float = 0.42,
        max_payout_pressure: float = 0.70,
        min_stack_bb: float = 14.0,
        max_active_players: int = 2,
        min_spr: float = 1.75,
        threshold_discount: float = 0.035,
        max_threshold_discount: float = 0.060,
        fold_equity_weight: float = 0.040,
        min_fold_equity: float = 0.38,
        flop_size: float = 0.33,
        max_stack_fraction: float = 0.18,
        require_initiative: bool = True,
        allow_position_proxy: bool = True,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.sample_quality_min = max(0.0, min(1.0, float(sample_quality_min)))
        self.min_equity = max(0.0, min(1.0, float(min_equity)))
        self.max_payout_pressure = max(0.0, min(1.0, float(max_payout_pressure)))
        self.min_stack_bb = max(0.0, float(min_stack_bb))
        self.max_active_players = max(2, int(max_active_players))
        self.min_spr = max(0.0, float(min_spr))
        self.threshold_discount = max(0.0, min(0.20, float(threshold_discount)))
        self.max_threshold_discount = max(self.threshold_discount, min(0.20, float(max_threshold_discount)))
        self.fold_equity_weight = max(0.0, min(0.20, float(fold_equity_weight)))
        self.min_fold_equity = max(0.0, min(1.0, float(min_fold_equity)))
        self.flop_size = max(0.05, float(flop_size))
        self.max_stack_fraction = max(0.0, min(1.0, float(max_stack_fraction)))
        self.require_initiative = bool(require_initiative)
        self.allow_position_proxy = bool(allow_position_proxy)

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled:
            return context
        reject = self._rejection_reason(context, game_state)
        if reject:
            return self._with_event(context, "reject", reason=reject)

        fold_equity = self._fold_equity(game_state)
        if fold_equity < self.min_fold_equity:
            return self._with_event(context, "reject", reason="low_fold_equity", fold_equity=fold_equity)

        amount = self._raise_amount(context)
        if amount <= 0:
            return self._with_event(context, "reject", reason="no_raise_amount", fold_equity=fold_equity)

        fold_bonus = max(0.0, fold_equity - self.min_fold_equity) * self.fold_equity_weight
        discount = min(self.max_threshold_discount, self.threshold_discount + fold_bonus)
        context = context.with_raise_threshold(context.raise_threshold - discount)
        return self._with_event(
            context,
            "threshold_discount",
            amount=amount,
            fold_equity=fold_equity,
            threshold_discount=discount,
        )

    def _rejection_reason(self, context: DecisionContext, game_state: Mapping[str, Any]) -> str:
        if context.forced_action is not None:
            return "already_forced"
        if context.street != 3:
            return "street"
        if context.call_amount != 0:
            return "facing_bet"
        if context.active_players > self.max_active_players:
            return "multiway"
        if context.stack_bb < self.min_stack_bb:
            return "short_stack"
        if context.payout_pressure > self.max_payout_pressure:
            return "payout_pressure"
        if context.pot_size <= 0 or context.max_raise_extra < max(1, context.min_raise):
            return "cannot_raise"
        if context.equity < self.min_equity:
            return "low_equity"
        if self.min_spr > 0 and context.stack_size / float(context.pot_size) < self.min_spr:
            return "low_spr"
        if self.require_initiative and not self._has_initiative(context, game_state):
            return "no_initiative"
        return ""

    def _has_initiative(self, context: DecisionContext, game_state: Mapping[str, Any]) -> bool:
        if "has_initiative" in game_state:
            return bool(game_state.get("has_initiative"))
        if context.spot_type in {"three_bet", "3bet", "four_bet", "4bet"}:
            return True
        if context.spot_type in {"srp", "single_raised"} and context.position in {"BTN", "CO", "HJ"}:
            return True
        return self.allow_position_proxy and context.position in {"BTN", "CO"} and context.spot_type == "unknown"

    def _fold_equity(self, game_state: Mapping[str, Any]) -> float:
        stats = self._stats(game_state.get("opponent_stats")) or self._stats(game_state.get("table_stats"))
        if not stats:
            return self.min_fold_equity
        tightness = max(0.0, 0.34 - stats["vpip"]) * 0.55
        passivity = max(0.0, 0.22 - stats["pfr"]) * 0.30
        low_reraise = max(0.0, 0.10 - stats["three_bet_rate"]) * 0.15
        return max(0.0, min(1.0, (0.34 + tightness + passivity + low_reraise) * stats["sample_quality"]))

    def _raise_amount(self, context: DecisionContext) -> int:
        target = int(max(context.big_blind, context.pot_size * self.flop_size))
        target = max(context.min_raise, target)
        if self.max_stack_fraction > 0:
            target = min(target, int(context.stack_size * self.max_stack_fraction))
        return min(context.max_raise_extra, max(context.min_raise, target))

    def _with_event(
        self,
        context: DecisionContext,
        decision: str,
        *,
        reason: str = "",
        amount: int = 0,
        fold_equity: float | None = None,
        threshold_discount: float = 0.0,
    ) -> DecisionContext:
        event = {
            "tool": self.name,
            "decision": decision,
            "amount": int(amount),
            "street": context.street,
            "position": context.position,
            "equity": context.equity,
            "raise_threshold": context.raise_threshold,
            "threshold_gap": context.raise_threshold - context.equity,
            "threshold_discount": threshold_discount,
            "pot_size": context.pot_size,
            "stack_bb": context.stack_bb,
            "payout_pressure": context.payout_pressure,
            "active_players": context.active_players,
        }
        if reason:
            event["reason"] = reason
        if fold_equity is not None:
            event["fold_equity"] = fold_equity
        return context.with_tool_event(event)

    def _stats(self, raw_stats: Any) -> Dict[str, float] | None:
        if not isinstance(raw_stats, dict):
            return None
        try:
            quality = max(0.0, min(1.0, float(raw_stats.get("sample_quality", 0.0) or 0.0)))
            if quality < self.sample_quality_min:
                return None
            return {
                "sample_quality": quality,
                "vpip": max(0.0, min(1.0, float(raw_stats.get("vpip", 0.25) or 0.0))),
                "pfr": max(0.0, min(1.0, float(raw_stats.get("pfr", 0.16) or 0.0))),
                "three_bet_rate": max(0.0, min(1.0, float(raw_stats.get("three_bet_rate", 0.08) or 0.0))),
            }
        except (TypeError, ValueError):
            return None


class BluffPressureTool:
    name = "bluff_pressure"

    def __init__(
        self,
        *,
        priority: int = 46,
        enabled: bool = True,
        sample_quality_min: float = 0.65,
        min_fold_equity: float = 0.50,
        min_equity: float = 0.42,
        max_equity: float = 0.54,
        max_threshold_gap: float = 0.07,
        max_payout_pressure: float = 0.65,
        min_stack_bb: float = 14.0,
        max_active_players: int = 2,
        avoid_low_spr: bool = True,
        min_spr: float = 2.0,
        allowed_streets: Iterable[int] | None = None,
        flop_size: float = 0.33,
        turn_size: float = 0.50,
        river_size_min: float | None = None,
        river_size_max: float | None = None,
        max_stack_fraction: float = 0.18,
        position_bonus: float = 0.06,
        initiative_bonus: float = 0.05,
        require_position_or_initiative: bool = True,
        min_ev_edge_pot_fraction: float = 0.03,
        required_fold_equity_safety_margin: float = 0.03,
        equity_fold_equity_credit: float = 0.15,
        max_equity_fold_equity_credit: float = 0.06,
        mode: str = "force_raise",
        threshold_discount: float = 0.035,
        max_threshold_discount: float = 0.055,
        leverage_max_payout_pressure: float | None = None,
        leverage_cover_fraction_min: float = 0.50,
        leverage_stack_ratio_min: float = 1.10,
        require_stack_advantage: bool = False,
        stack_advantage_cover_fraction_min: float = 0.50,
        stack_advantage_stack_ratio_min: float = 1.25,
        require_river_scare_card: bool = False,
        survival_payout_pressure_min: float = 1.0,
        survival_max_risk_stack_fraction: float = 1.0,
        survival_cover_fraction_min: float = 0.50,
        survival_stack_ratio_min: float = 1.10,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.sample_quality_min = max(0.0, min(1.0, float(sample_quality_min)))
        self.min_fold_equity = max(0.0, min(1.0, float(min_fold_equity)))
        self.min_equity = max(0.0, min(1.0, float(min_equity)))
        self.max_equity = max(self.min_equity, min(1.0, float(max_equity)))
        self.max_threshold_gap = max(0.0, min(1.0, float(max_threshold_gap)))
        self.max_payout_pressure = max(0.0, min(1.0, float(max_payout_pressure)))
        self.min_stack_bb = max(0.0, float(min_stack_bb))
        self.max_active_players = max(2, int(max_active_players))
        self.avoid_low_spr = bool(avoid_low_spr)
        self.min_spr = max(0.0, float(min_spr))
        self.allowed_streets = set(allowed_streets or (3, 4))
        self.flop_size = max(0.05, float(flop_size))
        self.turn_size = max(0.05, float(turn_size))
        self.river_size_min = None if river_size_min is None else max(0.05, float(river_size_min))
        raw_river_size_max = river_size_max if river_size_max is not None else river_size_min
        self.river_size_max = None if raw_river_size_max is None else max(0.05, float(raw_river_size_max))
        if self.river_size_min is not None and self.river_size_max is not None:
            self.river_size_max = max(self.river_size_min, self.river_size_max)
        self.max_stack_fraction = max(0.0, min(1.0, float(max_stack_fraction)))
        self.position_bonus = max(0.0, float(position_bonus))
        self.initiative_bonus = max(0.0, float(initiative_bonus))
        self.require_position_or_initiative = bool(require_position_or_initiative)
        self.min_ev_edge_pot_fraction = max(0.0, float(min_ev_edge_pot_fraction))
        self.required_fold_equity_safety_margin = max(0.0, min(1.0, float(required_fold_equity_safety_margin)))
        self.equity_fold_equity_credit = max(0.0, min(1.0, float(equity_fold_equity_credit)))
        self.max_equity_fold_equity_credit = max(0.0, min(1.0, float(max_equity_fold_equity_credit)))
        self.mode = str(mode)
        if self.mode not in {"force_raise", "threshold"}:
            raise ValueError("bluff_pressure mode must be 'force_raise' or 'threshold'")
        self.threshold_discount = max(0.0, min(0.20, float(threshold_discount)))
        self.max_threshold_discount = max(self.threshold_discount, min(0.20, float(max_threshold_discount)))
        raw_leverage_max = self.max_payout_pressure if leverage_max_payout_pressure is None else leverage_max_payout_pressure
        self.leverage_max_payout_pressure = max(self.max_payout_pressure, min(1.0, float(raw_leverage_max)))
        self.leverage_cover_fraction_min = max(0.0, min(1.0, float(leverage_cover_fraction_min)))
        self.leverage_stack_ratio_min = max(0.0, float(leverage_stack_ratio_min))
        self.require_stack_advantage = bool(require_stack_advantage)
        self.stack_advantage_cover_fraction_min = max(0.0, min(1.0, float(stack_advantage_cover_fraction_min)))
        self.stack_advantage_stack_ratio_min = max(0.0, float(stack_advantage_stack_ratio_min))
        self.require_river_scare_card = bool(require_river_scare_card)
        self.survival_payout_pressure_min = max(0.0, min(1.0, float(survival_payout_pressure_min)))
        self.survival_max_risk_stack_fraction = max(0.0, min(1.0, float(survival_max_risk_stack_fraction)))
        self.survival_cover_fraction_min = max(0.0, min(1.0, float(survival_cover_fraction_min)))
        self.survival_stack_ratio_min = max(0.0, float(survival_stack_ratio_min))

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled:
            return context
        structural_reject = self._structural_rejection_reason(context, game_state)
        if structural_reject:
            return self._with_reject_event(context, structural_reject)
        if self.require_position_or_initiative and not self._has_position_or_initiative(context, game_state):
            return self._with_reject_event(context, "no_position_or_initiative")
        fold_equity = self._fold_equity(context, game_state)
        if fold_equity < self.min_fold_equity:
            return self._with_reject_event(context, "low_fold_equity", fold_equity=fold_equity)
        amount = self._raise_amount(context)
        if amount <= 0:
            return self._with_reject_event(context, "no_raise_amount", fold_equity=fold_equity)
        if self.require_river_scare_card and not self._has_river_scare_card(context, game_state):
            return self._with_reject_event(context, "river_texture", amount=amount, fold_equity=fold_equity)
        if self.require_stack_advantage and not self._has_stack_advantage(context, game_state):
            return self._with_reject_event(context, "stack_disadvantage", amount=amount, fold_equity=fold_equity)
        if self._has_survival_risk(context, game_state, amount):
            return self._with_reject_event(context, "survival_risk", amount=amount, fold_equity=fold_equity)
        required_fold_equity = self._required_fold_equity(context, amount)
        if fold_equity < required_fold_equity:
            return self._with_reject_event(
                context,
                "required_fold_equity",
                amount=amount,
                fold_equity=fold_equity,
                required_fold_equity=required_fold_equity,
            )
        if not self._has_positive_bluff_ev(context, amount, fold_equity):
            return self._with_reject_event(
                context,
                "negative_bluff_ev",
                amount=amount,
                fold_equity=fold_equity,
                required_fold_equity=required_fold_equity,
            )
        if self.mode == "threshold":
            discount = min(self.max_threshold_discount, self.threshold_discount + max(0.0, fold_equity - self.min_fold_equity) * 0.05)
            context = context.with_raise_threshold(context.raise_threshold - discount)
            return context.with_tool_event(
                {
                    "tool": self.name,
                    "decision": "threshold_discount",
                    "amount": int(amount),
                    "street": context.street,
                    "position": context.position,
                    "equity": context.equity,
                    "raise_threshold": context.raise_threshold,
                    "threshold_gap": context.raise_threshold - context.equity,
                    "threshold_discount": discount,
                    "fold_equity": fold_equity,
                    "required_fold_equity": required_fold_equity,
                    "pot_size": context.pot_size,
                    "stack_bb": context.stack_bb,
                    "payout_pressure": context.payout_pressure,
                    "active_players": context.active_players,
                }
            )
        return context.with_forced_action("raise", amount).with_tool_event(
            {
                "tool": self.name,
                "decision": "force_raise",
                "amount": amount,
                "street": context.street,
                "position": context.position,
                "equity": context.equity,
                "raise_threshold": context.raise_threshold,
                "threshold_gap": context.raise_threshold - context.equity,
                "fold_equity": fold_equity,
                "required_fold_equity": required_fold_equity,
                "pot_size": context.pot_size,
                "stack_bb": context.stack_bb,
                "payout_pressure": context.payout_pressure,
                "active_players": context.active_players,
            }
        )

    def _structural_rejection_reason(self, context: DecisionContext, game_state: Mapping[str, Any]) -> str:
        if context.forced_action is not None:
            return "already_forced"
        if context.street not in self.allowed_streets:
            return "street"
        if context.call_amount != 0:
            return "facing_bet"
        if context.active_players > self.max_active_players:
            return "multiway"
        if context.stack_bb < self.min_stack_bb:
            return "short_stack"
        if context.payout_pressure > self.max_payout_pressure and not self._can_apply_leverage_pressure(
            context, game_state
        ):
            return "payout_pressure"
        if context.pot_size <= 0 or context.max_raise_extra < max(1, context.min_raise):
            return "cannot_raise"
        if not (self.min_equity <= context.equity <= min(self.max_equity, context.raise_threshold - 0.01)):
            return "equity_window"
        if context.raise_threshold - context.equity > self.max_threshold_gap:
            return "threshold_gap"
        if self.avoid_low_spr and context.pot_size > 0:
            spr = context.stack_size / float(context.pot_size)
            if spr < self.min_spr:
                return "low_spr"
        return ""

    def _can_apply_leverage_pressure(self, context: DecisionContext, game_state: Mapping[str, Any]) -> bool:
        if context.payout_pressure > self.leverage_max_payout_pressure:
            return False
        if self.leverage_max_payout_pressure <= self.max_payout_pressure:
            return False
        if self._cover_fraction(context, game_state) >= self.leverage_cover_fraction_min:
            return True
        avg_stack = derive_avg_table_stack(game_state)
        if avg_stack <= 0:
            return False
        return context.stack_size >= avg_stack * self.leverage_stack_ratio_min

    def _has_survival_risk(self, context: DecisionContext, game_state: Mapping[str, Any], amount: int) -> bool:
        if self.survival_payout_pressure_min >= 1.0:
            return False
        if context.payout_pressure < self.survival_payout_pressure_min:
            return False
        if context.stack_size <= 0:
            return False
        risk_fraction = float(amount) / float(context.stack_size)
        if risk_fraction <= self.survival_max_risk_stack_fraction:
            return False
        if self._cover_fraction(context, game_state) >= self.survival_cover_fraction_min:
            return False
        avg_stack = derive_avg_table_stack(game_state)
        if avg_stack > 0 and context.stack_size >= avg_stack * self.survival_stack_ratio_min:
            return False
        return True

    def _has_stack_advantage(self, context: DecisionContext, game_state: Mapping[str, Any]) -> bool:
        if self._cover_fraction(context, game_state) >= self.stack_advantage_cover_fraction_min:
            return True
        avg_stack = derive_avg_table_stack(game_state)
        if avg_stack <= 0:
            return False
        return context.stack_size >= avg_stack * self.stack_advantage_stack_ratio_min

    def _cover_fraction(self, context: DecisionContext, game_state: Mapping[str, Any]) -> float:
        table_stacks = game_state.get("table_stacks")
        if not isinstance(table_stacks, list) or len(table_stacks) <= 1:
            return 0.0
        hero_index = self._int(game_state.get("hero_table_index"), default=-1)
        covered = 0
        opponents = 0
        for index, raw_stack in enumerate(table_stacks):
            if index == hero_index:
                continue
            stack = self._float(raw_stack)
            if stack <= 0:
                continue
            opponents += 1
            if context.stack_size >= stack:
                covered += 1
        if opponents <= 0:
            return 0.0
        return covered / float(opponents)

    def _has_river_scare_card(self, context: DecisionContext, game_state: Mapping[str, Any]) -> bool:
        if context.street != 5:
            return True
        board_cards = game_state.get("board_cards")
        if not isinstance(board_cards, list) or len(board_cards) < 5:
            return False
        board = [self._card_texture(card) for card in board_cards[:5]]
        if any(card is None for card in board):
            return False
        prior = board[:4]
        river = board[4]
        assert river is not None
        prior_ranks = [card[0] for card in prior if card is not None]
        prior_suits = [card[1] for card in prior if card is not None and card[1] is not None]
        river_rank, river_suit = river

        if river_rank >= 12:
            return True
        if prior_ranks and river_rank > max(prior_ranks):
            return True
        if self._river_completes_flush(prior_suits, river_suit):
            return True
        if self._straight_window_count(prior_ranks) < self._straight_window_count(prior_ranks + [river_rank]):
            return True
        rank_counts = {rank: prior_ranks.count(rank) for rank in set(prior_ranks)}
        if rank_counts.get(river_rank, 0) > 0 and river_rank >= 10:
            return True
        return False

    def _card_texture(self, raw_card: Any) -> tuple[int, int | None] | None:
        try:
            card_int = int(raw_card)
        except (TypeError, ValueError):
            return None
        if 2 <= card_int <= 14:
            return card_int, None
        if Card is None:
            return None
        try:
            rank = int(Card.get_rank_int(card_int)) + 2
            suit = int(Card.get_suit_int(card_int))
        except Exception:
            return None
        if not (2 <= rank <= 14):
            return None
        return rank, suit

    def _river_completes_flush(self, prior_suits: list[int], river_suit: int | None) -> bool:
        if river_suit is None:
            return False
        return prior_suits.count(river_suit) == 2

    def _straight_window_count(self, ranks: Iterable[int]) -> int:
        rank_set = set(ranks)
        if 14 in rank_set:
            rank_set.add(1)
        count = 0
        for low in range(1, 11):
            if len(rank_set.intersection(range(low, low + 5))) >= 4:
                count += 1
        return count

    def _int(self, value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _float(self, value: Any) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return 0.0

    def _with_reject_event(
        self,
        context: DecisionContext,
        reason: str,
        *,
        amount: int = 0,
        fold_equity: float | None = None,
        required_fold_equity: float | None = None,
    ) -> DecisionContext:
        event = {
            "tool": self.name,
            "decision": "reject",
            "reason": reason,
            "amount": int(amount),
            "street": context.street,
            "position": context.position,
            "equity": context.equity,
            "raise_threshold": context.raise_threshold,
            "threshold_gap": context.raise_threshold - context.equity,
            "pot_size": context.pot_size,
            "stack_bb": context.stack_bb,
            "payout_pressure": context.payout_pressure,
            "active_players": context.active_players,
        }
        if fold_equity is not None:
            event["fold_equity"] = fold_equity
        if required_fold_equity is not None:
            event["required_fold_equity"] = required_fold_equity
        return context.with_tool_event(event)

    def _fold_equity(self, context: DecisionContext, game_state: Mapping[str, Any]) -> float:
        stats = self._stats(game_state.get("opponent_stats")) or self._stats(game_state.get("table_stats"))
        if not stats:
            return 0.0
        quality = stats["sample_quality"]
        vpip = stats["vpip"]
        pfr = stats["pfr"]
        three_bet = stats["three_bet_rate"]

        tightness = max(0.0, 0.30 - vpip) * 0.85
        passivity = max(0.0, 0.18 - pfr) * 0.45
        low_reraise = max(0.0, 0.10 - three_bet) * 0.35
        score = 0.32 + tightness + passivity + low_reraise
        if context.position in {"BTN", "CO"}:
            score += self.position_bonus
        if self._has_initiative(context, game_state):
            score += self.initiative_bonus
        return max(0.0, min(1.0, score * quality))

    def _has_initiative(self, context: DecisionContext, game_state: Mapping[str, Any]) -> bool:
        if "has_initiative" in game_state:
            return bool(game_state.get("has_initiative"))
        return context.spot_type in {"srp", "single_raised"} and context.position in {"BTN", "CO", "HJ"}

    def _has_position_or_initiative(self, context: DecisionContext, game_state: Mapping[str, Any]) -> bool:
        return context.position in {"BTN", "CO"} or self._has_initiative(context, game_state)

    def _has_positive_bluff_ev(self, context: DecisionContext, amount: int, fold_equity: float) -> bool:
        pot = float(context.pot_size)
        bet = float(amount)
        if pot <= 0 or bet <= 0:
            return False
        called_ev = context.equity * (pot + bet) - (1.0 - context.equity) * bet
        total_ev = fold_equity * pot + (1.0 - fold_equity) * called_ev
        return total_ev >= pot * self.min_ev_edge_pot_fraction

    def _required_fold_equity(self, context: DecisionContext, amount: int) -> float:
        pot = float(context.pot_size)
        risk = float(amount)
        if pot <= 0.0 or risk <= 0.0:
            return 1.0
        pure_bluff_required = risk / (risk + pot)
        equity_credit = min(
            self.max_equity_fold_equity_credit,
            max(0.0, context.equity) * self.equity_fold_equity_credit,
        )
        required = pure_bluff_required + self.required_fold_equity_safety_margin - equity_credit
        return max(self.min_fold_equity, min(1.0, required))

    def _raise_amount(self, context: DecisionContext) -> int:
        fraction = self._bet_fraction(context)
        target = int(max(context.big_blind, context.pot_size * fraction))
        target = max(context.min_raise, target)
        if self.max_stack_fraction > 0:
            target = min(target, int(context.stack_size * self.max_stack_fraction))
        return min(context.max_raise_extra, max(context.min_raise, target))

    def _bet_fraction(self, context: DecisionContext) -> float:
        if context.street == 3:
            return self.flop_size
        if context.street == 5 and self.river_size_min is not None and self.river_size_max is not None:
            if self.river_size_max <= self.river_size_min:
                return self.river_size_min
            gap = max(0.0, context.raise_threshold - context.equity)
            pressure = gap / self.max_threshold_gap if self.max_threshold_gap > 0 else 1.0
            pressure = max(0.0, min(1.0, pressure))
            return self.river_size_min + (self.river_size_max - self.river_size_min) * pressure
        return self.turn_size

    def _stats(self, raw_stats: Any) -> Dict[str, float] | None:
        if not isinstance(raw_stats, dict):
            return None
        try:
            quality = max(0.0, min(1.0, float(raw_stats.get("sample_quality", 0.0) or 0.0)))
            if quality < self.sample_quality_min:
                return None
            return {
                "sample_quality": quality,
                "vpip": max(0.0, min(1.0, float(raw_stats.get("vpip", 0.25) or 0.0))),
                "pfr": max(0.0, min(1.0, float(raw_stats.get("pfr", 0.16) or 0.0))),
                "three_bet_rate": max(0.0, min(1.0, float(raw_stats.get("three_bet_rate", 0.08) or 0.0))),
            }
        except (TypeError, ValueError):
            return None


class FirstInOpenChartTool:
    """Open an unopened preflop pot from a raise-first-in chart.

    The equity thresholds measure a hand against every player still to act as
    a caller with a random hand, so at a full table no hand reaches the raise
    line and even aces are folded. In that one spot this tool decides instead:
    a hand in the seat's chart raises to the open size, any other hand folds.
    Below ``jam_below_bb`` a chart hand moves all in instead of raising small.
    """

    name = "first_in_open_chart"

    def __init__(
        self,
        *,
        priority: int = 25,
        enabled: bool = True,
        jam_below_bb: float = 12.0,
        pressure_per_seat: float = 0.25,
        charts: Mapping[Any, Any] | None = None,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        self.jam_below_bb = max(0.0, float(jam_below_bb))
        # Payout pressure that moves the opener one seat tighter (0 = never).
        self.pressure_per_seat = max(0.0, float(pressure_per_seat))
        self.charts = expand_charts(charts or DEFAULT_OPEN_CHARTS)

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled or context.forced_action is not None:
            return context
        if context.street != 0 or context.spot_type != "unknown" or context.call_amount <= 0:
            return context
        if context.max_raise_extra < max(1, context.min_raise) or context.open_size <= 0:
            return context
        hand = _hand_key(game_state.get("hole_cards"))
        if hand is None:
            return context

        steps = int(context.payout_pressure / self.pressure_per_seat) if self.pressure_per_seat > 0 else 0
        seat = chart_seat(context.active_players - 1, steps)
        in_chart = hand in self.charts.get(seat, frozenset())
        jam = context.stack_bb < self.jam_below_bb
        amount = 0
        if in_chart:
            # The engine adds a raise amount on top of the call, so opening
            # *to* the open size means raising by the difference.
            raise_by = max(context.min_raise, context.open_size - context.call_amount)
            amount = context.max_raise_extra if jam else min(context.max_raise_extra, raise_by)
        forced = context.with_forced_action("raise" if in_chart else "fold", amount)
        return forced.with_tool_event(
            {
                "tool": self.name,
                "decision": ("jam" if jam else "open") if in_chart else "fold",
                "hand": hand,
                "players_behind": context.active_players - 1,
                "chart_seat": seat,
                "amount": amount,
            }
        )


class FacingOpenDefendTool:
    """Answer one preflop open-raise from calculated equity.

    The equity thresholds measure the hand against every player left as a
    random-hand caller: heads-up the big blind calls 92% of hands, and with
    players behind the cutoff folds queens to an early open. Here the hand is
    measured against the opener's range (the opening chart of their seat):
    call an all-in when the equity covers the pot odds; against a normal open
    re-raise for value above ``value_equity``, call when the equity the hand
    can realise covers the pot odds, otherwise fold. A hand realises less of
    its equity out of position and the weaker it is (``realization_slope``).
    """

    name = "facing_open_defend"

    def __init__(
        self,
        *,
        priority: int = 26,
        enabled: bool = True,
        value_equity: float = 0.60,
        realization_in_position: float = 1.0,
        realization_out_of_position: float = 0.85,
        realization_slope: float = 1.2,
        margin_per_player_behind: float = 0.04,
        reraise_multiple_in_position: float = 3.0,
        reraise_multiple_out_of_position: float = 3.5,
        jam_stack_fraction: float = 0.33,
        pressure_weight: float = 0.10,
        raise_by_ev: bool = False,
        fold_to_three_bet: float = 0.50,
        faced_three_bet_full: float = 8.0,
        caller_fold_rate: float = 0.80,
        behind_fold_rate: float = 0.90,
        min_raise_ev_bb: float = 1.0,
        four_bet_share: float = 0.15,
        suited_realization: float = 0.0,
        pair_realization: float = 0.0,
        connector_realization: float = 0.0,
        raise_over_call_bb: float = 0.0,
        raise_over_call_bb_by_position: Mapping[str, float] | None = None,
        position_margin_below_equity: float | None = None,
        suited_bluffs_only: bool = False,
        three_bet_charts: Mapping[str, Mapping[Any, Any]] | None = None,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        # Per hero position, e.g. {"BB": {"1": "QQ+, AKs, ...", "5": ...}}:
        # against an open from that seat (opener_seat numbering) a chart hand
        # re-raises and any other hand only calls or folds by EV. A solver's
        # re-raise range is wider and more balanced than the EV model's.
        self.three_bet_charts = {
            str(pos): expand_charts(charts) for pos, charts in (three_bet_charts or {}).items()
        }
        # With raise_by_ev the re-raise is chosen by EV against calling and
        # folding: everyone folds -> the pot; the opener continues with the
        # top (1 - fold) of the range -> realised equity of the bigger pot.
        # The opener's fold rate moves from ``fold_to_three_bet`` to their
        # observed rate over ``faced_three_bet_full`` faced 3-bets.
        self.raise_by_ev = bool(raise_by_ev)
        self.fold_to_three_bet = max(0.0, min(0.95, float(fold_to_three_bet)))
        self.faced_three_bet_full = max(1.0, float(faced_three_bet_full))
        self.caller_fold_rate = max(0.0, min(1.0, float(caller_fold_rate)))
        self.behind_fold_rate = max(0.0, min(1.0, float(behind_fold_rate)))
        self.min_raise_ev_bb = float(min_raise_ev_bb)
        # Share of the opener's continues that 4-bet all in: the hero then
        # calls with equity against that top slice or loses the re-raise.
        self.four_bet_share = max(0.0, min(1.0, float(four_bet_share)))
        # Playability: added to the realised share of equity (see
        # playability_bonus). A 3-bet must beat calling by raise_over_call_bb,
        # and with suited_bluffs_only a 3-bet that loses when called (a
        # bluff) is made only with a suited hand.
        self.playability = dict(
            suited=float(suited_realization), pair=float(pair_realization), connector=float(connector_realization)
        )
        self.raise_over_call_bb = max(0.0, float(raise_over_call_bb))
        # Per-seat margin in place of raise_over_call_bb, e.g. {"BB": 3.0}:
        # the big blind closes the action and calls cheaply, so a 3-bet there
        # has to beat a call by more than from the small blind or the button.
        self.raise_over_call_bb_by_position = {
            str(k): max(0.0, float(v)) for k, v in (raise_over_call_bb_by_position or {}).items()
        }
        # With a value here the per-seat margin applies only to hands whose
        # equity against the opener's continuing range is below it: value
        # hands (aces to tens, ace-king) keep re-raising, close re-raises with
        # small pairs and weak aces become calls.
        self.position_margin_below_equity = (
            None if position_margin_below_equity is None else float(position_margin_below_equity)
        )
        self.suited_bluffs_only = bool(suited_bluffs_only)
        self.value_equity = float(value_equity)
        self.realization_in_position = float(realization_in_position)
        self.realization_out_of_position = float(realization_out_of_position)
        # Share of equity realised at 50% equity; it falls by ``slope`` per
        # point of equity below that.
        self.realization_slope = max(0.0, float(realization_slope))
        self.margin_per_player_behind = max(0.0, float(margin_per_player_behind))
        self.reraise_multiple_in_position = float(reraise_multiple_in_position)
        self.reraise_multiple_out_of_position = float(reraise_multiple_out_of_position)
        # A re-raise that would put in more than this share of the stack is a jam.
        self.jam_stack_fraction = float(jam_stack_fraction)
        self.pressure_weight = max(0.0, float(pressure_weight))

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled or context.forced_action is not None:
            return context
        if context.street != 0 or context.call_amount <= 0:
            return context
        facing_all_in = context.spot_type in {"all_in_pressure", "allin"}
        if not facing_all_in and context.spot_type not in {"srp", "single_raised"}:
            return context
        seat = opener_seat(game_state)
        hand = _hand_key(game_state.get("hole_cards"))
        if seat is None or hand is None:
            return context
        posted = _posted_chips(context, game_state)
        if facing_all_in and posted > context.big_blind:
            # The hero raised and was moved all in on: a re-raise range, for
            # which the tightest opening chart stands in.
            seat = 8
        equity = open_chart_equity().get(seat, {}).get(hand)
        if equity is None:
            return context

        # In the blinds the hero plays the hand out of position, except big
        # blind against a small-blind open.
        in_position = context.position not in {"SB", "BB"} or (context.position == "BB" and seat == 1)
        realization = self.realization_in_position if in_position else self.realization_out_of_position
        realization = max(0.4, realization - self.realization_slope * max(0.0, 0.5 - equity))
        realization += playability_bonus(hand, **self.playability)
        players_behind = max(0, context.active_players - 2) if context.position != "BB" else 0
        pressure = context.payout_pressure * self.pressure_weight
        call_needs = (
            context.call_amount / float(context.pot_size + context.call_amount)
            + players_behind * self.margin_per_player_behind
            + pressure
        )

        action, amount = "fold", 0
        can_raise = context.max_raise_extra >= max(1, context.min_raise)
        ev_detail: dict[str, Any] = {}
        if facing_all_in:
            # Called all-in chips see all five cards: the full equity counts.
            if equity >= call_needs:
                action = "call"
        elif self.raise_by_ev:
            action, amount, ev_detail = self._choose_by_ev(
                context, game_state, hand, seat, equity, realization, in_position,
                posted, call_needs, pressure, can_raise,
            )
        elif equity >= self.value_equity + pressure and can_raise:
            # The open's size is what the hero owes plus what is already posted.
            open_to = context.call_amount + posted
            multiple = self.reraise_multiple_in_position if in_position else self.reraise_multiple_out_of_position
            raise_by = max(context.min_raise, int(open_to * multiple) - open_to)
            if context.call_amount + raise_by > context.stack_size * self.jam_stack_fraction:
                raise_by = context.max_raise_extra
            action, amount = "raise", min(context.max_raise_extra, raise_by)
        elif equity * realization >= call_needs or context.call_amount >= context.stack_size and equity >= call_needs:
            action = "call"
        return context.with_forced_action(action, amount).with_tool_event(
            {
                "tool": self.name,
                "decision": action,
                "hand": hand,
                "opener_seat": seat,
                "equity": equity,
                "call_needs": round(call_needs, 4),
                "in_position": in_position,
                "facing_all_in": facing_all_in,
                "amount": amount,
                **ev_detail,
            }
        )

    def _raise_margin_bb(self, position: str, continue_equity: float | None) -> float:
        margin = self.raise_over_call_bb_by_position.get(position)
        if margin is None:
            return self.raise_over_call_bb
        cutoff = self.position_margin_below_equity
        if cutoff is not None and continue_equity is not None and continue_equity >= cutoff:
            return self.raise_over_call_bb
        return margin

    def _reraise_by(self, context: DecisionContext, posted: int, in_position: bool) -> int:
        open_to = context.call_amount + posted
        multiple = self.reraise_multiple_in_position if in_position else self.reraise_multiple_out_of_position
        raise_by = max(context.min_raise, int(open_to * multiple) - open_to)
        if context.call_amount + raise_by > context.stack_size * self.jam_stack_fraction:
            raise_by = context.max_raise_extra
        return min(context.max_raise_extra, raise_by)

    def _opener_fold_rate(self, game_state: Mapping[str, Any]) -> float:
        # Two-level Beta shrinkage: the table's fold-to-3-bet rate moves the
        # default, then the opener's own rate moves the table read. Each prior
        # counts as faced_three_bet_full observations, so short samples move
        # the read only part of the way.
        rate = self.fold_to_three_bet
        for key in ("table_stats", "opponent_stats"):
            rate = self._shrunk_fold_rate(rate, game_state.get(key))
        return rate

    def _shrunk_fold_rate(self, prior_rate: float, stats: Any) -> float:
        if not isinstance(stats, Mapping):
            return prior_rate
        try:
            faced = max(0.0, float(stats.get("faced_three_bet_count", 0) or 0))
            observed = max(0.0, min(0.95, float(stats.get("fold_to_three_bet_rate", 0.0) or 0.0)))
        except (TypeError, ValueError):
            return prior_rate
        prior = self.faced_three_bet_full
        if prior + faced <= 0:
            return prior_rate
        return (prior_rate * prior + observed * faced) / (prior + faced)

    def _choose_by_ev(
        self, context, game_state, hand, seat, equity, realization, in_position,
        posted, call_needs, pressure, can_raise,
    ) -> tuple[str, int, dict[str, Any]]:
        pot = float(context.pot_size)
        big_blind = float(max(1, context.big_blind))
        pot_odds = context.call_amount / (pot + context.call_amount)
        # Calling: realised equity of the pot, less the same margin the
        # equity line asks for players still behind and payout pressure.
        call_ev = realization * equity * (pot + context.call_amount) - context.call_amount
        call_ev -= (call_needs - pot_odds) * (pot + context.call_amount)

        raise_ev = None
        raise_by = 0
        continue_equity = None
        if can_raise:
            raise_by = self._reraise_by(context, posted, in_position)
            invested = float(context.call_amount + raise_by)
            open_to = context.call_amount + posted
            callers = max(0, round((pot - 1.5 * big_blind - open_to) / float(max(1, open_to))))
            # Still to act: everyone left but the hero, the opener and the callers.
            behind = 0 if context.position == "BB" else max(0, context.active_players - 2 - callers)
            opener_fold = self._opener_fold_rate(game_state)
            all_fold = opener_fold * self.caller_fold_rate**callers * self.behind_fold_rate**behind
            chart_width = _default_chart_width(seat)
            continue_equity = top_range_equity(hand, chart_width * (1.0 - opener_fold)) or equity
            jam = context.call_amount + raise_by >= context.stack_size
            opener_left = float(game_state.get("opponent_stack_size") or context.stack_size)
            opener_adds = min(float(raise_by), opener_left)
            called_pot = pot + invested + opener_adds
            if jam:
                called_ev = continue_equity * called_pot - invested
            else:
                continue_realization = max(
                    0.4,
                    (self.realization_in_position if in_position else self.realization_out_of_position)
                    - self.realization_slope * max(0.0, 0.5 - continue_equity),
                )
                continue_realization += playability_bonus(hand, **self.playability)
                flat_ev = continue_realization * continue_equity * called_pot - invested
                stack = float(context.stack_size)
                behind_both = min(stack, opener_left + open_to)
                four_bet_width = chart_width * (1.0 - opener_fold) * self.four_bet_share
                four_bet_equity = top_range_equity(hand, four_bet_width) or continue_equity
                # Calling the 4-bet jam risks the whole stack; folding loses the re-raise.
                versus_four_bet = max(-invested, four_bet_equity * (pot + behind_both + stack) - stack)
                called_ev = (1.0 - self.four_bet_share) * flat_ev + self.four_bet_share * versus_four_bet
            raise_ev = all_fold * pot + (1.0 - all_fold) * called_ev - pressure * invested

        detail = {
            "call_ev_bb": round(call_ev / big_blind, 2),
            "raise_ev_bb": None if raise_ev is None else round(raise_ev / big_blind, 2),
        }
        chart = self.three_bet_charts.get(context.position, {}).get(seat)
        if chart is not None:
            detail["three_bet_chart"] = hand in chart
            if raise_ev is not None and hand in chart:
                return "raise", raise_by, detail
            if call_ev > 0 or (context.call_amount >= context.stack_size and equity >= call_needs):
                return "call", 0, detail
            return "fold", 0, detail
        bluff_ok = not self.suited_bluffs_only or hand.endswith("s") or raise_ev is None or (raise_ev - all_fold * pot) >= 0
        if (
            raise_ev is not None
            and raise_ev >= self.min_raise_ev_bb * big_blind
            and raise_ev > call_ev + self._raise_margin_bb(context.position, continue_equity) * big_blind
            and bluff_ok
        ):
            return "raise", raise_by, detail
        if call_ev > 0 or (context.call_amount >= context.stack_size and equity >= call_needs):
            return "call", 0, detail
        return "fold", 0, detail



class LimpedPotTool:
    """Play a limped preflop pot from calculated equity.

    The equity thresholds limp behind with queens and ace-king and raise only
    kings and aces. Here the hand is measured against a limping range:
    raise to isolate when the equity is high enough for the players still
    behind, limp behind (or complete) when realised equity covers the pot
    odds, otherwise fold. In the big blind the choice is raise or check.
    """

    name = "limped_pot"

    def __init__(
        self,
        *,
        priority: int = 27,
        enabled: bool = True,
        raise_equity: float = 0.54,
        raise_margin_per_player_behind: float = 0.01,
        out_of_position_margin: float = 0.03,
        realization_in_position: float = 1.0,
        realization_out_of_position: float = 0.85,
        realization_slope: float = 1.2,
        call_margin: float = 0.12,
        call_margin_per_player_behind: float = 0.04,
        jam_below_bb: float = 12.0,
        pressure_weight: float = 0.10,
        raise_by_ev: bool = False,
        limper_fold_rate: float = 0.35,
        passive_limper_fold_rate: float = 0.10,
        behind_fold_rate: float = 0.90,
        continue_equity_shift: float = 0.20,
        passive_size_boost: float = 1.0,
        min_raise_ev_bb: float = 1.0,
        sample_quality_min: float = 0.35,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        # With raise_by_ev the raise is chosen by its EV instead of the
        # equity line: chance everyone folds x pot + the called case. How
        # often a limper folds to the raise comes from the table's stats.
        self.raise_by_ev = bool(raise_by_ev)
        self.limper_fold_rate = max(0.0, min(1.0, float(limper_fold_rate)))
        self.passive_limper_fold_rate = max(0.0, min(1.0, float(passive_limper_fold_rate)))
        self.behind_fold_rate = max(0.0, min(1.0, float(behind_fold_rate)))
        # A limper who folds part of the range continues with the better part.
        self.continue_equity_shift = max(0.0, float(continue_equity_shift))
        # Against limpers who do not fold, raise this much more of the limped money.
        self.passive_size_boost = max(0.0, float(passive_size_boost))
        self.min_raise_ev_bb = float(min_raise_ev_bb)
        self.sample_quality_min = max(0.0, min(1.0, float(sample_quality_min)))
        self.raise_equity = float(raise_equity)
        self.raise_margin_per_player_behind = max(0.0, float(raise_margin_per_player_behind))
        self.out_of_position_margin = max(0.0, float(out_of_position_margin))
        self.realization_in_position = float(realization_in_position)
        self.realization_out_of_position = float(realization_out_of_position)
        self.realization_slope = max(0.0, float(realization_slope))
        # Limping behind needs this much more than the pot odds: a limped
        # hand rarely wins the pot without improving.
        self.call_margin = max(0.0, float(call_margin))
        self.call_margin_per_player_behind = max(0.0, float(call_margin_per_player_behind))
        self.jam_below_bb = max(0.0, float(jam_below_bb))
        self.pressure_weight = max(0.0, float(pressure_weight))

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled or context.forced_action is not None:
            return context
        if context.street != 0 or context.spot_type != "limped":
            return context
        hand = _hand_key(game_state.get("hole_cards"))
        equity = open_chart_equity().get(LIMP_SEAT, {}).get(hand) if hand else None
        if equity is None:
            return context

        # Money in the pot beyond the blinds is the limps (and any antes).
        limped = max(0, context.pot_size - context.big_blind - context.big_blind // 2)
        limpers = max(1, round(limped / float(context.big_blind)))
        # The blinds play out of position, except the big blind against a
        # small blind that completed.
        in_position = context.position not in {"SB", "BB"} or (
            context.position == "BB" and context.active_players == 2
        )
        players_behind = 0 if context.position == "BB" else max(0, context.active_players - 1 - limpers)
        pressure = context.payout_pressure * self.pressure_weight
        raise_needs = (
            self.raise_equity
            + players_behind * self.raise_margin_per_player_behind
            + (0.0 if in_position else self.out_of_position_margin)
            + pressure
        )

        action, amount = ("call", 0) if context.call_amount <= 0 else ("fold", 0)
        can_raise = context.max_raise_extra >= max(1, context.min_raise)
        base = self.realization_in_position if in_position else self.realization_out_of_position
        passive = _table_call_share(game_state, self.sample_quality_min) if self.raise_by_ev else 0.0
        # Raise to the open size plus the limped money, more against callers.
        raise_by = max(
            context.min_raise,
            context.open_size + int(limped * (1.0 + passive * self.passive_size_boost)) - context.call_amount,
        )
        if context.stack_bb < self.jam_below_bb:
            raise_by = context.max_raise_extra
        raise_by = min(context.max_raise_extra, raise_by)
        raise_ev = None
        if self.raise_by_ev and can_raise:
            limper_folds = self.limper_fold_rate + passive * (self.passive_limper_fold_rate - self.limper_fold_rate)
            all_fold = limper_folds ** limpers * self.behind_fold_rate ** players_behind
            called_equity = equity - self.continue_equity_shift * limper_folds
            realization = max(0.4, base - self.realization_slope * max(0.0, 0.5 - called_equity))
            invested = context.call_amount + raise_by
            caller_adds = max(0, _posted_chips(context, game_state) + invested - context.big_blind)
            called_ev = realization * called_equity * (context.pot_size + invested + caller_adds) - invested
            raise_ev = all_fold * context.pot_size + (1.0 - all_fold) * called_ev - pressure * invested
            wants_raise = raise_ev >= self.min_raise_ev_bb * context.big_blind
        else:
            wants_raise = equity >= raise_needs and can_raise
        if wants_raise:
            action, amount = "raise", raise_by
        elif context.call_amount > 0:
            realization = max(0.4, base - self.realization_slope * max(0.0, 0.5 - equity))
            call_needs = (
                context.call_amount / float(context.pot_size + context.call_amount)
                + self.call_margin
                + players_behind * self.call_margin_per_player_behind
                + pressure
            )
            if equity * realization >= call_needs:
                action = "call"
        return context.with_forced_action(action, amount).with_tool_event(
            {
                "tool": self.name,
                "decision": action,
                "hand": hand,
                "equity": equity,
                "raise_needs": round(raise_needs, 4),
                "limpers": limpers,
                "players_behind": players_behind,
                "passive": round(passive, 3),
                "raise_ev": None if raise_ev is None else round(raise_ev, 1),
                "amount": amount,
            }
        )


class FacingReraiseTool:
    """Answer a preflop re-raise (3-bet, 4-bet, or a jam over the hero's
    raise) from calculated equity.

    The re-raiser's range is the top X% of hands. X comes from the spot
    (``three_bet_width``, ``four_bet_width``; a jam is wider the shorter the
    jammer: ``jam_width_bb`` / jam size in BB) and moves toward the
    re-raiser's own observed 3-bet rate as their sample grows.

    Facing an all-in: call when equity covers the pot odds. Otherwise, with a
    stack short enough to jam, compare jam EV (their folds win the pot, their
    continues are the top ``continue_share`` of the range), call EV (realised
    equity times the pot) and fold. Deeper, re-raise above ``value_equity``,
    call when realised equity covers the pot odds, else fold.
    """

    name = "facing_reraise"

    def __init__(
        self,
        *,
        priority: int = 24,
        enabled: bool = True,
        three_bet_width: float = 0.11,
        four_bet_width: float = 0.035,
        three_bet_bluff_share: float = 0.30,
        four_bet_bluff_share: float = 0.15,
        bluff_proxy_width: float = 0.40,
        five_bet_width: float = 0.02,
        jam_width_bb: float = 2.7,
        continue_share: float = 0.70,
        four_bet_continue_share: float = 0.90,
        value_equity: float = 0.60,
        jam_below_bb: float = 45.0,
        realization_in_position: float = 0.95,
        realization_out_of_position: float = 0.80,
        realization_slope: float = 1.2,
        margin_per_player_behind: float = 0.04,
        reraise_multiple: float = 2.3,
        pressure_weight: float = 0.10,
        stats_weight: float = 1.0,
        sample_quality_min: float = 0.35,
        value_only_three_bet_rate: float = 0.03,
        suited_realization: float = 0.0,
        pair_realization: float = 0.0,
        connector_realization: float = 0.0,
        width_scale: Optional[Mapping[str, float]] = None,
        defend_charts: Optional[Mapping[str, Mapping[str, Any]]] = None,
        chart_max_three_bet_bb: float = 12.0,
        chart_max_observed_three_bet: float = 0.15,
    ):
        self.priority = int(priority)
        self.enabled = bool(enabled)
        # 6-max "<opener> vs <3-bettor>" (UTG, HJ, CO, BTN, SB, BB) ->
        # {"four_bet": range, "call": range}: a solver's answer to a 3-bet of
        # normal size (to at most chart_max_three_bet_bb); any other hand
        # folds. A re-raiser seen 3-betting chart_max_observed_three_bet or
        # more keeps the adaptive equity line instead.
        self.defend_charts = {
            str(spot): {
                key: expand_range(r if isinstance(r, str) else ", ".join(r))
                for key, r in ranges.items()
                if key in ("four_bet", "call")
            }
            for spot, ranges in (defend_charts or {}).items()
        }
        self.chart_max_three_bet_bb = float(chart_max_three_bet_bb)
        self.chart_max_observed_three_bet = float(chart_max_observed_three_bet)
        # "<hero position> vs <re-raiser position>" -> factor on the 3-bet
        # range width, after the re-raiser's observed rate: that rate is over
        # all positions, and a blind 3-bets a steal far wider (solver BB vs
        # SB ~20%). v22 folded AQo, KQs, KJs in the SB to a BB 3-bet and only
        # called AK, where the solver 4-bets it.
        self.width_scale = {str(key): max(0.2, float(value)) for key, value in (width_scale or {}).items()}
        self.value_only_three_bet_rate = max(0.0, float(value_only_three_bet_rate))
        self.playability = dict(
            suited=float(suited_realization), pair=float(pair_realization), connector=float(connector_realization)
        )
        self.three_bet_width = float(three_bet_width)
        self.four_bet_width = float(four_bet_width)
        self.five_bet_width = float(five_bet_width)
        # A re-raise range is value (the top of it) plus bluffs; the hero's
        # equity against the bluffs is taken as equity against a wide range.
        self.three_bet_bluff_share = max(0.0, min(0.9, float(three_bet_bluff_share)))
        self.four_bet_bluff_share = max(0.0, min(0.9, float(four_bet_bluff_share)))
        self.bluff_proxy_width = float(bluff_proxy_width)
        self.jam_width_bb = max(0.0, float(jam_width_bb))
        # Share of the value part of a 3-bet (4-bet) range that calls a jam (bluffs fold), before the chips
        # the re-raiser already committed (their bet / their stack) add to it.
        self.continue_share = max(0.05, min(1.0, float(continue_share)))
        self.four_bet_continue_share = max(0.05, min(1.0, float(four_bet_continue_share)))
        self.value_equity = float(value_equity)
        self.jam_below_bb = max(0.0, float(jam_below_bb))
        self.realization_in_position = float(realization_in_position)
        self.realization_out_of_position = float(realization_out_of_position)
        self.realization_slope = max(0.0, float(realization_slope))
        self.margin_per_player_behind = max(0.0, float(margin_per_player_behind))
        self.reraise_multiple = max(2.0, float(reraise_multiple))
        self.pressure_weight = max(0.0, float(pressure_weight))
        self.stats_weight = max(0.0, min(1.0, float(stats_weight)))
        self.sample_quality_min = max(0.0, min(1.0, float(sample_quality_min)))

    def _observed_three_bet_rate(self, game_state: Mapping[str, Any]) -> tuple[float, float]:
        """(sample weight 0..1, observed 3-bet rate) of the re-raiser; weight 0
        without a usable sample."""

        stats = game_state.get("opponent_stats")
        if not isinstance(stats, Mapping):
            return 0.0, 0.0
        try:
            quality = max(0.0, min(1.0, float(stats.get("sample_quality", 0.0) or 0.0)))
            observed = float(stats.get("three_bet_rate", 0.0) or 0.0)
        except (TypeError, ValueError):
            return 0.0, 0.0
        if quality < self.sample_quality_min:
            return 0.0, 0.0
        return self.stats_weight * quality, max(0.0, min(0.30, observed))

    def _defend_chart(
        self, context: DecisionContext, game_state: Mapping[str, Any], posted: int
    ) -> Optional[Mapping[str, frozenset]]:
        if not self.defend_charts or context.spot_type != "three_bet":
            return None
        table_size = len(game_state.get("table_stacks") or ()) or 6
        if table_size != 6:
            return None
        names = {"UTG_1": "HJ", "UTG_2": "CO"}
        hero = names.get(context.position, context.position)
        aggressor = str(game_state.get("opponent_position") or "")
        chart = self.defend_charts.get(f"{hero} vs {names.get(aggressor, aggressor)}")
        if chart is None:
            return None
        three_bet_to = (context.call_amount + posted) / float(max(1, context.big_blind))
        if three_bet_to > self.chart_max_three_bet_bb:
            return None
        weight, observed = self._observed_three_bet_rate(game_state)
        if weight > 0 and observed >= self.chart_max_observed_three_bet:
            return None
        return chart

    def _width(self, context: DecisionContext, game_state: Mapping[str, Any], facing_all_in: bool, posted: int) -> float:
        if facing_all_in:
            jam_bb = (context.call_amount + posted) / float(max(1, context.big_blind))
            width = self.jam_width_bb / max(1.0, jam_bb)
        elif context.spot_type == "three_bet":
            width = self.three_bet_width
        elif context.spot_type == "four_bet":
            width = self.four_bet_width
        else:
            width = self.five_bet_width
        weight, observed = self._observed_three_bet_rate(game_state)
        if weight > 0 and context.spot_type == "three_bet" and observed > 0:
            width += weight * (max(0.02, observed) - width)
        if context.spot_type == "three_bet" and not facing_all_in and self.width_scale:
            aggressor = str(game_state.get("opponent_position") or "")
            width *= self.width_scale.get(f"{context.position} vs {aggressor}", 1.0)
        return max(0.02, min(0.40, width))

    def apply(self, context: DecisionContext, game_state: Mapping[str, Any]) -> DecisionContext:
        if not self.enabled or context.forced_action is not None:
            return context
        if context.street != 0 or context.call_amount <= 0:
            return context
        posted = _posted_chips(context, game_state)
        facing_all_in = context.spot_type in {"all_in_pressure", "allin"}
        if facing_all_in:
            # Only a jam over the hero's own raise; open-jams are facing_open_defend's.
            if posted <= context.big_blind:
                return context
        elif context.spot_type not in {"three_bet", "four_bet", "five_bet_plus"}:
            return context
        hand = _hand_key(game_state.get("hole_cards"))
        if hand is None:
            return context
        width = self._width(context, game_state, facing_all_in, posted)
        if facing_all_in:
            bluffs = 0.0
        elif context.spot_type == "three_bet":
            bluffs = self.three_bet_bluff_share
        else:
            bluffs = self.four_bet_bluff_share
        weight, observed = self._observed_three_bet_rate(game_state)
        if weight > 0 and bluffs > 0:
            # A player who re-raises rarely re-raises for value: no bluffs at
            # ``value_only_three_bet_rate`` or below, the full share at the
            # default 3-bet width.
            span = max(0.01, self.three_bet_width - self.value_only_three_bet_rate)
            observed_share = max(0.0, min(1.0, (observed - self.value_only_three_bet_rate) / span))
            bluffs *= 1.0 + weight * (observed_share - 1.0)
        value_width = width * (1.0 - bluffs)
        value_equity = top_range_equity(hand, value_width)
        bluff_equity = top_range_equity(hand, self.bluff_proxy_width)
        if value_equity is None or bluff_equity is None:
            return context
        equity = (1.0 - bluffs) * value_equity + bluffs * bluff_equity

        aggressor = str(game_state.get("opponent_position") or "")
        in_position = context.position not in {"SB", "BB"} and aggressor in {"SB", "BB"} or (
            context.position == "BB" and aggressor == "SB"
        )
        realization = self.realization_in_position if in_position else self.realization_out_of_position
        realization = max(0.4, realization - self.realization_slope * max(0.0, 0.5 - equity))
        realization += playability_bonus(hand, **self.playability)
        players_behind = max(0, context.active_players - 2)
        pressure = context.payout_pressure * self.pressure_weight
        pot_odds = context.call_amount / float(context.pot_size + context.call_amount)
        call_needs = pot_odds + players_behind * self.margin_per_player_behind + pressure
        big_blind = float(max(1, context.big_blind))
        can_raise = context.max_raise_extra >= max(1, context.min_raise)

        action, amount, jam_ev, call_ev = "fold", 0, None, None
        if facing_all_in or context.call_amount >= context.stack_size:
            if equity >= call_needs:
                action = "call"
        elif context.stack_size / big_blind <= self.jam_below_bb:
            # Chips the hero adds by jamming, and what the re-raiser can match.
            stack = float(context.stack_size)
            opponent_left = float(game_state.get("opponent_stack_size") or stack)
            villain_adds = min(stack - context.call_amount, opponent_left)
            their_bet = float(context.call_amount + posted)
            committed = their_bet / max(1.0, their_bet + opponent_left)
            base_share = self.continue_share if context.spot_type == "three_bet" else self.four_bet_continue_share
            continue_share = min(1.0, base_share + committed)
            continue_equity = top_range_equity(hand, value_width * continue_share) or value_equity
            fold_share = 1.0 - (1.0 - bluffs) * continue_share
            pot = float(context.pot_size)
            jam_ev = fold_share * pot + (1.0 - fold_share) * (
                continue_equity * (pot + context.call_amount + villain_adds + (stack - context.call_amount)) - stack
            )
            jam_ev -= pressure * stack
            call_ev = realization * equity * (pot + context.call_amount) - context.call_amount
            call_ev -= (call_needs - pot_odds) * (pot + context.call_amount)
            if can_raise and jam_ev > max(0.0, call_ev):
                action, amount = "raise", context.max_raise_extra
            elif call_ev > 0:
                action = "call"
        elif (chart := self._defend_chart(context, game_state, posted)) is not None:
            if hand in chart.get("four_bet", ()) and can_raise:
                raise_to = (context.call_amount + posted) * self.reraise_multiple
                raise_by = max(context.min_raise, int(raise_to - posted - context.call_amount))
                if context.call_amount + raise_by > context.stack_size * 0.4:
                    raise_by = context.max_raise_extra
                action, amount = "raise", min(context.max_raise_extra, raise_by)
            elif hand in chart.get("call", ()) or hand in chart.get("four_bet", ()):
                action = "call"
        elif equity >= self.value_equity + pressure and can_raise:
            raise_to = (context.call_amount + posted) * self.reraise_multiple
            raise_by = max(context.min_raise, int(raise_to - posted - context.call_amount))
            if context.call_amount + raise_by > context.stack_size * 0.4:
                raise_by = context.max_raise_extra
            action, amount = "raise", min(context.max_raise_extra, raise_by)
        elif equity * realization >= call_needs:
            action = "call"
        return context.with_forced_action(action, amount).with_tool_event(
            {
                "tool": self.name,
                "decision": action,
                "hand": hand,
                "range_width": round(width, 4),
                "equity": round(equity, 4),
                "call_needs": round(call_needs, 4),
                "jam_ev_bb": None if jam_ev is None else round(jam_ev / big_blind, 2),
                "call_ev_bb": None if call_ev is None else round(call_ev / big_blind, 2),
                "in_position": in_position,
                "facing_all_in": facing_all_in,
                "amount": amount,
            }
        )


@lru_cache(maxsize=16)
def _default_chart_width(seat: int) -> float:
    """Share of all hands in the default opening chart of ``seat``."""

    return combos(expand_charts(DEFAULT_OPEN_CHARTS)[seat]) / 1326.0


def _posted_chips(context: DecisionContext, game_state: Mapping[str, Any]) -> int:
    """Chips the hero already has in front: ``current_bet`` when the caller
    gives it, else the blind of the hero's position."""

    try:
        return max(0, int(game_state["current_bet"]))
    except (KeyError, TypeError, ValueError):
        return {"BB": context.big_blind, "SB": context.big_blind // 2}.get(context.position, 0)


def _table_call_share(game_state: Mapping[str, Any], sample_quality_min: float) -> float:
    """How passive the table has been preflop, 0..1: the share of its voluntary
    hands that were calls, scaled by the sample. 0 without a usable sample."""

    stats = game_state.get("table_stats")
    if not isinstance(stats, Mapping):
        return 0.0
    try:
        quality = max(0.0, min(1.0, float(stats.get("sample_quality", 0.0) or 0.0)))
        vpip = float(stats.get("vpip", 0.0) or 0.0)
        calls = float(stats.get("preflop_call_rate", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if quality < sample_quality_min or vpip <= 0:
        return 0.0
    # A table of raisers calls with about a quarter of its hands, one of
    # callers with 60% and more.
    return max(0.0, min(1.0, (calls / vpip - 0.25) / 0.35)) * quality


_RANKS = "23456789TJQKA"


def playability_bonus(hand: str, *, suited: float, pair: float, connector: float) -> float:
    """Extra equity realisation for a hand that plays well after the flop:
    suited hands (flushes), pocket pairs (sets) and connected hands
    (straights; a one-gap counts half). ``hand`` is a key like 'JTs'."""

    if not hand or len(hand) < 2:
        return 0.0
    high, low = _RANKS.find(hand[0]), _RANKS.find(hand[1])
    if high == low:
        return pair
    bonus = suited if hand.endswith("s") else 0.0
    gap = abs(high - low)
    if gap == 1 or (high == 12 and low == 0):
        bonus += connector
    elif gap == 2:
        bonus += connector * 0.5
    return bonus


def _hand_key(raw_cards: Any) -> str | None:
    if Card is None:
        return None
    try:
        first, second = (int(card) for card in raw_cards)
        return hand_key(
            Card.get_rank_int(first), Card.get_suit_int(first),
            Card.get_rank_int(second), Card.get_suit_int(second),
        )
    except (TypeError, ValueError):
        return None


TOOL_REGISTRY = {
    "icm_pressure": ICMPressureTool,
    "ICMPressureTool": ICMPressureTool,
    "preflop_reraise_tightness": PreflopReraiseTightnessTool,
    "PreflopReraiseTightnessTool": PreflopReraiseTightnessTool,
    "table_adaptation": TableAdaptationTool,
    "TableAdaptationTool": TableAdaptationTool,
    "button_steal": ButtonStealTool,
    "ButtonStealTool": ButtonStealTool,
    "endgame_conversion": EndgameConversionTool,
    "EndgameConversionTool": EndgameConversionTool,
    "cbet_pressure": ContinuationPressureTool,
    "ContinuationPressureTool": ContinuationPressureTool,
    "bluff_pressure": BluffPressureTool,
    "BluffPressureTool": BluffPressureTool,
    "first_in_open_chart": FirstInOpenChartTool,
    "FirstInOpenChartTool": FirstInOpenChartTool,
    "facing_open_defend": FacingOpenDefendTool,
    "FacingOpenDefendTool": FacingOpenDefendTool,
    "limped_pot": LimpedPotTool,
    "LimpedPotTool": LimpedPotTool,
    "facing_reraise": FacingReraiseTool,
    "FacingReraiseTool": FacingReraiseTool,
}


def register_bot_tool(cls: type, *, override: bool = False) -> type:
    """Register a BotTool class so it is usable from config `params.tools[]`.

    Registers under both the snake-case tool type (``cls.name``) and the class
    name (``cls.__name__``). Idempotent: re-registering the same class is a
    no-op. Raises on a genuine key clash unless ``override=True``. Returns
    ``cls`` so it can be used as a decorator.
    """
    snake = getattr(cls, "name", None)
    pascal = cls.__name__
    if not snake:
        raise ValueError(f"{pascal} must define a class attr `name` (snake_case tool type)")
    for key in (snake, pascal):
        existing = TOOL_REGISTRY.get(key)
        if existing is not None and existing is not cls and not override:
            raise ValueError(
                f"bot tool key {key!r} already registered to {existing.__name__}; "
                f"pass override=True to replace"
            )
        TOOL_REGISTRY[key] = cls
    return cls


def _tool_param_names(cls: type) -> list[str]:
    """Keyword param names accepted by a tool's ``__init__`` (excluding self)."""
    signature = inspect.signature(cls.__init__)
    return [
        name
        for name, param in signature.parameters.items()
        if name != "self"
        and param.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    ]


def available_decision_tools() -> Dict[str, Dict[str, Any]]:
    catalog: Dict[str, Dict[str, Any]] = {}
    seen: set[type] = set()
    for cls in TOOL_REGISTRY.values():
        if cls in seen:
            continue
        seen.add(cls)
        catalog[cls.name] = {"class": cls.__name__, "params": _tool_param_names(cls)}
    return catalog


def build_bot_tools(specs: Iterable[Mapping[str, Any] | str] | None) -> list[BotTool]:
    tools: list[BotTool] = []
    for raw_spec in specs or []:
        if isinstance(raw_spec, str):
            spec: Mapping[str, Any] = {"type": raw_spec}
        else:
            spec = dict(raw_spec)
        if not bool(spec.get("enabled", True)):
            continue
        tool_type = str(spec.get("type") or spec.get("tool") or spec.get("name") or "")
        try:
            tool_class = TOOL_REGISTRY[tool_type]
        except KeyError as exc:
            available = ", ".join(sorted(TOOL_REGISTRY))
            raise ValueError(f"unknown bot tool {tool_type!r}; available tools: {available}") from exc
        params = dict(spec.get("params", {}) or {})
        params.update({
            key: value
            for key, value in spec.items()
            if key not in {"type", "tool", "name", "params"} and value is not None
        })
        tools.append(tool_class(**params))
    return sorted(tools, key=lambda tool: tool.priority)
