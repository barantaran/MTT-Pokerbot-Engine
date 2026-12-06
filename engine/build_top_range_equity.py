"""Build engine/top_range_equity.json: the all-in equity of each of the 169
starting hands against the top X% of hands, for a grid of X.

Re-raise and re-jam ranges are modelled as the top X% of hands, ranked by
equity against a random hand; X comes from the re-raiser's stack and the
table's stats at decision time (engine/bot_tools.py, facing_reraise).

    python -m engine.build_top_range_equity [iterations]
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

from engine.build_open_chart_equity import all_classes, class_combos, seat_equities

OUTPUT = Path(__file__).with_name("top_range_equity.json")
WIDTHS = (0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22, 0.26, 0.30, 0.40)


def top_range(order: list[str], width: float) -> list[str]:
    total = sum(len(class_combos(hand)) for hand in order)
    picked, combos = [], 0
    for hand in order:
        if picked and combos >= width * total:
            break
        picked.append(hand)
        combos += len(class_combos(hand))
    return picked


def main() -> None:
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    classes = all_classes()
    # Ranking needs more samples than the table: neighbours differ by ~1%.
    _, vs_random = seat_equities((-1, classes, iterations * 6))
    order = sorted(classes, key=lambda hand: -vs_random[hand])
    jobs = [(index, top_range(order, width), iterations) for index, width in enumerate(WIDTHS)]
    with Pool(min(8, len(jobs))) as pool:
        table = dict(pool.map(seat_equities, jobs))
    payload = {
        "iterations": iterations,
        "order": order,
        "equity": {f"{WIDTHS[index]:.2f}": table[index] for index in sorted(table)},
    }
    OUTPUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUTPUT} ({iterations} iterations per hand)")


if __name__ == "__main__":
    main()
