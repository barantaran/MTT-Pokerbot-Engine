"""Build engine/open_chart_equity.json: the all-in equity of each of the 169
starting hands against each seat's opening range and against the limping
range (engine/open_charts.py).

The defend tool reads the table instead of estimating at decision time.
Rerun after changing the opening charts:

    python -m engine.build_open_chart_equity [iterations]
"""

from __future__ import annotations

import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

from treys import Card, Evaluator

from engine.open_charts import DEFAULT_OPEN_CHARTS, LIMP_SEAT, RANKS, expand_charts, limp_range

OUTPUT = Path(__file__).with_name("open_chart_equity.json")
SUITS = "shdc"
DECK = [rank + suit for rank in RANKS for suit in SUITS]


def class_combos(hand: str) -> list[tuple[str, str]]:
    high, low = hand[0], hand[1]
    if high == low:
        return [(high + a, low + b) for i, a in enumerate(SUITS) for b in SUITS[i + 1:]]
    if hand.endswith("s"):
        return [(high + s, low + s) for s in SUITS]
    return [(high + a, low + b) for a in SUITS for b in SUITS if a != b]


def all_classes() -> list[str]:
    classes = []
    for i in range(len(RANKS) - 1, -1, -1):
        for j in range(i, -1, -1):
            if i == j:
                classes.append(RANKS[i] * 2)
            else:
                classes += [f"{RANKS[i]}{RANKS[j]}s", f"{RANKS[i]}{RANKS[j]}o"]
    return classes


def seat_equities(args: tuple[int, list[str], int]) -> tuple[int, dict[str, float]]:
    seat, chart, iterations = args
    evaluator = Evaluator()
    ints = {card: Card.new(card) for card in DECK}
    opener_combos = [combo for hand in chart for combo in class_combos(hand)]
    result: dict[str, float] = {}
    for hand in all_classes():
        rng = random.Random(f"{seat}:{hand}")
        hero_combos = class_combos(hand)
        won = 0.0
        done = 0
        while done < iterations:
            hero = rng.choice(hero_combos)
            villain = rng.choice(opener_combos)
            if set(hero) & set(villain):
                continue
            dead = set(hero) | set(villain)
            board = [ints[card] for card in rng.sample([c for c in DECK if c not in dead], 5)]
            hero_rank = evaluator.evaluate(board, [ints[hero[0]], ints[hero[1]]])
            villain_rank = evaluator.evaluate(board, [ints[villain[0]], ints[villain[1]]])
            won += 1.0 if hero_rank < villain_rank else 0.5 if hero_rank == villain_rank else 0.0
            done += 1
        result[hand] = round(won / iterations, 4)
    return seat, result


def main() -> None:
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    charts = expand_charts(DEFAULT_OPEN_CHARTS)
    jobs = [(seat, sorted(hands), iterations) for seat, hands in charts.items()]
    jobs.append((LIMP_SEAT, sorted(limp_range()), iterations))
    with Pool(len(jobs)) as pool:
        table = dict(pool.map(seat_equities, jobs))
    payload = {
        "iterations": iterations,
        "equity": {str(seat): table[seat] for seat in sorted(table)},
    }
    OUTPUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUTPUT} ({iterations} iterations per hand)")


if __name__ == "__main__":
    main()
