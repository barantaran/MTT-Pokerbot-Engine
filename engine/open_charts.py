"""Raise-first-in charts: which starting hands open an unopened pot.

Keyed by the number of players still to act behind the opener, which names
the seat at any table size (2 behind is always the button), unlike the
engine's position labels (at 6 players the cutoff is labelled "UTG_2").

The ranges are standard published 9-max opening ranges written out by hand,
not solver exports. Replace them through the tool's ``charts`` param.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping

RANKS = "23456789TJQKA"

# players behind -> range. 1 = small blind, 2 = button, ... 8 = under the gun.
DEFAULT_OPEN_CHARTS: dict[int, str] = {
    8: "66+, ATs+, A5s, A4s, KTs+, QTs+, JTs, T9s, 98s, AJo+, KQo",
    7: "55+, A9s+, A5s, A4s, A3s, KTs+, QTs+, JTs, T9s, 98s, 87s, AJo+, KQo",
    6: "44+, A8s+, A5s, A4s, A3s, A2s, K9s+, QTs+, J9s+, T9s, 98s, 87s, ATo+, KQo",
    5: "33+, A2s+, K9s+, Q9s+, J9s+, T9s, 98s, 87s, 76s, ATo+, KJo+",
    4: "22+, A2s+, K8s+, Q9s+, J9s+, T8s+, 98s, 87s, 76s, 65s, ATo+, KTo+, QJo",
    3: "22+, A2s+, K5s+, Q8s+, J8s+, T8s+, 97s+, 86s+, 76s, 65s, 54s, A8o+, K9o+, QTo+, JTo",
    2: "22+, A2s+, K2s+, Q4s+, J6s+, T6s+, 96s+, 85s+, 75s+, 64s+, 54s, 43s, "
       "A2o+, K8o+, Q9o+, J9o+, T8o+, 98o",
    1: "22+, A2s+, K2s+, Q5s+, J7s+, T7s+, 96s+, 86s+, 75s+, 65s, 54s, "
       "A2o+, K9o+, Q9o+, J9o+, T9o",
}

# Key of the limping range in the equity table.
LIMP_SEAT = 0


def limp_range() -> frozenset[str]:
    """Hands assumed to limp: playable on the button, too weak for a
    lojack open. A strong player raises the rest or folds."""

    charts = expand_charts(DEFAULT_OPEN_CHARTS)
    return charts[2] - charts[5]


# Loosest seat first: tightening for ICM walks down this list.
SEATS_LOOSE_TO_TIGHT = (2, 1, 3, 4, 5, 6, 7, 8)


def expand_range(text: str) -> frozenset[str]:
    """"77+, ATs+, KQo" -> {"77", ..., "AA", "ATs", ..., "AKs", "KQo"}.

    "+" on a pair runs up to aces; on a non-pair it raises the low card up to
    one below the high card.
    """

    hands: set[str] = set()
    for token in (part.strip() for part in text.split(",")):
        if not token:
            continue
        plus = token.endswith("+")
        body = token[:-1] if plus else token
        high, low, kind = body[0], body[1], body[2:]
        if high not in RANKS or low not in RANKS or kind not in {"", "s", "o"}:
            raise ValueError(f"bad range token {token!r}")
        hi, lo = RANKS.index(high), RANKS.index(low)
        if (hi == lo) != (kind == "") or hi < lo:
            raise ValueError(f"bad range token {token!r}")
        if hi == lo:
            tops = range(hi, len(RANKS)) if plus else [hi]
            hands.update(RANKS[r] * 2 for r in tops)
        else:
            lows = range(lo, hi) if plus else [lo]
            hands.update(f"{high}{RANKS[r]}{kind}" for r in lows)
    return frozenset(hands)


def expand_charts(charts: Mapping[int | str, str | Iterable[str]]) -> dict[int, frozenset[str]]:
    return {
        int(seat): expand_range(hands if isinstance(hands, str) else ", ".join(hands))
        for seat, hands in charts.items()
    }


def hand_key(rank_a: int, suit_a: int, rank_b: int, suit_b: int) -> str:
    """Ranks 0..12 (deuce..ace) -> "AKs" / "AKo" / "QQ"."""

    hi, lo = max(rank_a, rank_b), min(rank_a, rank_b)
    if hi == lo:
        return RANKS[hi] * 2
    return f"{RANKS[hi]}{RANKS[lo]}{'s' if suit_a == suit_b else 'o'}"


def combos(hands: Iterable[str]) -> int:
    return sum(6 if len(h) == 2 else 4 if h.endswith("s") else 12 for h in hands)


def chart_seat(players_behind: int, tighten_steps: int = 0) -> int:
    """The chart seat for an opener with this many players behind, moved
    ``tighten_steps`` seats tighter."""

    seat = max(1, min(8, int(players_behind)))
    index = SEATS_LOOSE_TO_TIGHT.index(seat) + max(0, int(tighten_steps))
    return SEATS_LOOSE_TO_TIGHT[min(index, len(SEATS_LOOSE_TO_TIGHT) - 1)]


# Engine position labels in order of action; the first seat to act is "UTG"
# at any table size, so the label alone does not name the seat.
_ENGINE_EARLY_LABELS = ("UTG", "UTG_1", "UTG_2", "LJ", "HJ", "CO")


def opener_seat(game_state: Mapping[str, Any]) -> int | None:
    """Players that were still to act behind the preflop raiser when they opened.

    ``opponent_seats_behind`` wins when the caller knows it. Otherwise it comes
    from the engine's position label and the table size.
    """

    explicit = game_state.get("opponent_seats_behind")
    if explicit is not None:
        return max(1, min(8, int(explicit)))
    label = str(game_state.get("opponent_position") or "").upper()
    if label == "BTN":
        return 2
    if label == "SB":
        return 1
    if label not in _ENGINE_EARLY_LABELS:
        return None
    table_size = len(game_state.get("table_stacks") or ()) or 9
    return max(3, min(8, table_size - 1 - _ENGINE_EARLY_LABELS.index(label)))


@lru_cache(maxsize=1)
def open_chart_equity() -> dict[int, dict[str, float]]:
    """hand -> all-in equity against each seat's opening range, and under
    ``LIMP_SEAT`` against the limping range
    (built by engine/build_open_chart_equity.py)."""

    payload = json.loads(Path(__file__).with_name("open_chart_equity.json").read_text())
    return {int(seat): dict(hands) for seat, hands in payload["equity"].items()}


@lru_cache(maxsize=1)
def _top_range_table() -> tuple[tuple[float, ...], dict[float, dict[str, float]]]:
    payload = json.loads(Path(__file__).with_name("top_range_equity.json").read_text())
    table = {float(width): dict(hands) for width, hands in payload["equity"].items()}
    return tuple(sorted(table)), table


def top_range_equity(hand: str, width: float) -> float | None:
    """All-in equity of ``hand`` against the top ``width`` share of hands
    (built by engine/build_top_range_equity.py), interpolated between the
    built widths and clamped to their span."""

    widths, table = _top_range_table()
    width = max(widths[0], min(widths[-1], float(width)))
    upper = next(w for w in widths if w >= width)
    lower = max((w for w in widths if w <= width), default=upper)
    low_eq, high_eq = table[lower].get(hand), table[upper].get(hand)
    if low_eq is None or high_eq is None:
        return None
    if upper == lower:
        return low_eq
    share = (width - lower) / (upper - lower)
    return low_eq + share * (high_eq - low_eq)
