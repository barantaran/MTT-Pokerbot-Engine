"""Coarse flop textures, for choosing c-bet sizes the way solvers do.

GTOpen flop reports (95 flops each, single-raised and 3-bet pots) group
into a handful of textures with clearly different strategies:

- ``high_dry``: K-, Q-, J- or T-high, disconnected: bet most of the range
  small (33%).
- ``paired``: bet often and small.
- ``ace_high``: the caller holds many aces too; check about half and bet the
  rest polar (small or an overbet).
- ``monotone``: check about half, bet small.
- ``low_wet``: 9-high or lower, or connected boards: check more, bet bigger.

Only the flop's three cards are classified. Cards may be strings ("Td") or
treys integers, as the table hands them to bots.
"""

from __future__ import annotations

from collections import Counter
from typing import Sequence, Union

from treys import Card

RANKS = "23456789TJQKA"
TEXTURES = ("high_dry", "paired", "ace_high", "monotone", "low_wet")


def _text(card: Union[str, int]) -> str:
    return Card.int_to_str(card) if isinstance(card, int) else str(card)


def _rank(card: Union[str, int]) -> int:
    return RANKS.index(_text(card)[0].upper())


def _suit(card: Union[str, int]) -> str:
    return _text(card)[1].lower()


def connectedness(ranks: Sequence[int]) -> int:
    """Most distinct ranks inside one five-rank window (the ace plays low too)."""

    unique = set(ranks)
    if 12 in unique:
        unique = unique | {-1}
    return max(sum(1 for r in unique if low <= r <= low + 4) for low in range(-1, 9))


def flop_texture(board: Sequence[str]) -> str:
    cards = list(board)[:3]
    if len(cards) < 3:
        raise ValueError("flop_texture needs the three flop cards")
    ranks = sorted((_rank(card) for card in cards), reverse=True)
    suits = Counter(_suit(card) for card in cards)
    if max(suits.values()) == 3:
        return "monotone"
    if len(set(ranks)) < 3:
        return "paired"
    if ranks[0] == RANKS.index("A"):
        return "ace_high"
    connected = connectedness(ranks)
    two_tone = max(suits.values()) == 2
    wet = connected >= 3 or (two_tone and connected >= 2 and ranks[0] - ranks[2] <= 5)
    if ranks[0] >= RANKS.index("T") and not wet:
        return "high_dry"
    return "low_wet"


def strong_draw(hole: Sequence[Union[str, int]], board: Sequence[Union[str, int]]) -> bool:
    """A flush draw or an open-ended straight draw that uses a hole card, on
    the flop or turn: the hands solvers bluff big with before the river.
    Gutshots and made straights or flushes are not draws here."""

    if len(board) not in (3, 4) or len(hole) != 2:
        return False
    cards = list(hole) + list(board)
    suits = Counter(_suit(card) for card in cards)
    hole_suits = {_suit(card) for card in hole}
    if any(count >= 5 for count in suits.values()):
        return False
    if any(suits[suit] == 4 for suit in hole_suits):
        return True
    ranks = {_rank(card) for card in cards}
    hole_ranks = {_rank(card) for card in hole}
    if 12 in ranks:
        ranks |= {-1}
    if 12 in hole_ranks:
        hole_ranks |= {-1}
    if any(all(r in ranks for r in range(low, low + 5)) for low in range(-1, 9)):
        return False  # a made straight
    for low in range(0, 9):  # low - 1 and low + 4 both exist as ranks: open-ended
        run = range(low, low + 4)
        if all(r in ranks for r in run) and hole_ranks & set(run) and low + 3 <= 11:
            return True
    return False
