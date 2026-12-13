"""Regular No-Limit Hold'em cash games: one table, fixed blinds, bb/100.

A *deal* is one seeded deck. With ``rotate_seats`` each deal is played once
per seat with the lineup rotated one seat each time, so every bot plays every
seat's cards from that seat's position (duplicate poker). Card luck then
largely cancels between bots and bb/100 converges in far fewer hands.

Stacks are reset to ``stack_bb`` big blinds before every hand: every hand is a
clean 100bb (by default) spot, and the rotated replays of one deal start equal.

Bots keep their memory and the table keeps its public stats across the whole
chunk a worker plays, as a HUD would at a real table.

    python3 -m engine.cash_session --config configs/cash/<config>.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

from engine.fixed_bot_mtt_evaluation import (
    _build_bots,
    _expand_named_lineup,
    _load_bot_library,
    _worker_init,
)
from engine.phase22_small_mtt_engine_simulation import (
    _engine_overrides,
    _seed_everything,
    temporary_engine_config,
)
from engine.bot_factory import BOT_REGISTRY, population_for_spec
from engine.player_state import PlayerState
from engine.table import Table


ENGINE_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CashTableConfig:
    seats: int = 6
    small_blind: int = 50
    big_blind: int = 100
    stack_bb: float = 100.0
    rake_pct: float = 0.0
    rake_cap_bb: float = 0.0
    rotate_seats: bool = True

    @property
    def stack(self) -> int:
        return int(round(self.stack_bb * self.big_blind))

    @property
    def blinds(self) -> Dict[str, int]:
        return {"small": int(self.small_blind), "big": int(self.big_blind)}

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | None) -> "CashTableConfig":
        raw = dict(raw or {})
        known = {name: raw[name] for name in cls.__dataclass_fields__ if name in raw}
        config = cls(**known)
        if config.seats < 2:
            raise ValueError("cash table needs at least 2 seats")
        if not 0 < config.small_blind <= config.big_blind:
            raise ValueError("cash blinds need 0 < small_blind <= big_blind")
        if not 0.0 <= config.rake_pct < 1.0:
            raise ValueError("rake_pct must be in [0, 1)")
        return config


def position_labels(seats: int) -> List[str]:
    """Labels by seat offset from the button: 6 seats -> BTN SB BB UTG HJ CO."""

    if seats == 2:
        return ["BTN", "BB"]
    late = ["UTG1", "UTG2", "LJ", "HJ", "CO"]
    rest = seats - 3
    return ["BTN", "SB", "BB"] + (["UTG"] + late[len(late) - (rest - 1):] if rest else [])


def new_cash_table(config: CashTableConfig, table_id: int = 0) -> Table:
    table = Table(table_id=table_id)
    table.game_type = "cash"
    table.rake_pct = float(config.rake_pct)
    table.rake_cap = int(round(config.rake_cap_bb * config.big_blind))
    return table


def play_cash_hand(
    table: Table,
    bots: Sequence[Any],
    config: CashTableConfig,
    deck_seed: int | None,
) -> tuple[List[int], List[Dict[str, Any]]]:
    """Play one hand with ``bots[i]`` in seat ``i`` and the button on seat 0.

    Returns each seat's net chips and the hand's events.
    """

    if len(bots) != config.seats:
        raise ValueError(f"cash hand needs {config.seats} bots, got {len(bots)}")
    stack = config.stack
    table.players = [PlayerState(bot, stack) for bot in bots]
    seats = list(table.players)
    table.button_idx = len(seats) - 1  # play_hand moves it one seat, onto seat 0
    table.deck_seed = deck_seed
    table.starting_field = len(seats)
    table.players_left = len(seats)
    table.paid_places = 0
    table.payouts = {}
    _busted, events = table.play_hand(config.blinds)
    return [player.stack - stack for player in seats], events


def _hand_flags(events: Sequence[Mapping[str, Any]]) -> Dict[str, Dict[str, bool]]:
    """Per player: saw the flop, went to showdown, won money at showdown."""

    players = []
    folded_preflop = set()
    flop_seen = False
    showdown = set()
    won_showdown = set()
    for event in events:
        kind = event.get("type")
        if kind == "hand_start":
            players = [str(row.get("name")) for row in event.get("players", [])]
        elif kind == "action" and event.get("action") == "fold" and event.get("street") == "preflop":
            folded_preflop.add(str(event.get("player")))
        elif kind == "board":  # a preflop all-in runout also sees the flop
            flop_seen = True
        elif kind == "showdown":
            showdown.add(str(event.get("player")))
        elif kind == "award_pot" and event.get("showdown") and int(event.get("amount", 0) or 0) > 0:
            won_showdown.add(str(event.get("player")))
    return {
        name: {
            "saw_flop": flop_seen and name not in folded_preflop,
            "showdown": name in showdown,
            "won_showdown": name in won_showdown,
        }
        for name in players
    }


def _run_chunk(payload: Dict[str, Any]) -> Dict[str, Any]:
    config = CashTableConfig.from_mapping(payload["cash"])
    engine_config = dict(payload["engine_config"])
    deal_seeds: List[int] = [int(seed) for seed in payload["deal_seeds"]]
    _seed_everything(int(payload["worker_seed"]))
    started = time.time()
    with temporary_engine_config(_engine_overrides(engine_config)):
        bots, name_to_population = _build_bots(
            dict(payload["lineup"]), engine_config, list(payload.get("lineup_variants", []))
        )
        if len(bots) != config.seats:
            raise ValueError(f"lineup has {len(bots)} bots for {config.seats} seats")
        labels = position_labels(config.seats)
        table = new_cash_table(config, table_id=int(payload.get("worker_index", 0)))

        # population -> one net (chips) per deal, summed over its seats and rotations
        deal_nets: Dict[str, List[int]] = {pop: [] for pop in set(name_to_population.values())}
        by_position: Dict[str, Dict[str, List[int]]] = {
            pop: {label: [0, 0] for label in labels} for pop in deal_nets
        }
        flags_total: Dict[str, Dict[str, int]] = {
            pop: {"hands": 0, "saw_flop": 0, "showdown": 0, "won_showdown": 0} for pop in deal_nets
        }
        rake_total = 0
        rotations = config.seats if config.rotate_seats else 1
        log = None
        if payload.get("log_hands"):
            log_dir = Path(str(payload["log_hands"]))
            log_dir.mkdir(parents=True, exist_ok=True)
            log = (log_dir / f"hands_{int(payload.get('worker_index', 0)):03d}.jsonl").open("w")

        for deal_seed in deal_seeds:
            order = list(bots)
            random.Random(deal_seed).shuffle(order)  # neighbours change per deal
            this_deal = {pop: 0 for pop in deal_nets}
            for rotation in range(rotations):
                seated = order[rotation:] + order[:rotation]
                nets, events = play_cash_hand(table, seated, config, deal_seed)
                if log is not None:
                    log.write(json.dumps({
                        "deal_seed": deal_seed,
                        "rotation": rotation,
                        "big_blind": config.big_blind,
                        "seats": [
                            {"name": bot.name, "population": name_to_population[bot.name], "position": labels[i]}
                            for i, bot in enumerate(seated)
                        ],
                        "nets": nets,
                        "events": events,
                    }, default=str) + "\n")
                flags = _hand_flags(events)
                rake_total += sum(int(e.get("amount", 0) or 0) for e in events if e.get("type") == "rake")
                for seat, (bot, net) in enumerate(zip(seated, nets)):
                    pop = name_to_population[bot.name]
                    this_deal[pop] += net
                    by_position[pop][labels[seat]][0] += 1
                    by_position[pop][labels[seat]][1] += net
                    row = flags_total[pop]
                    row["hands"] += 1
                    for key, value in flags.get(bot.name, {}).items():
                        row[key] += int(value)
            for pop, net in this_deal.items():
                deal_nets[pop].append(net)
        if log is not None:
            log.close()

        preflop: Dict[str, Dict[str, float]] = {}
        for bot in bots:
            pop = name_to_population[bot.name]
            snap = table.stats_tracker.player_snapshot(bot.name)
            weights = preflop.setdefault(pop, {})
            hands = float(snap.get("player_hands_observed", 0) or 0)
            for key in ("vpip", "pfr", "three_bet_rate", "fold_to_three_bet_rate"):
                weights[key] = weights.get(key, 0.0) + float(snap.get(key, 0.0) or 0.0) * hands
            weights["_hands"] = weights.get("_hands", 0.0) + hands

    seats_per_pop: Dict[str, int] = {}
    for bot in bots:
        pop = name_to_population[bot.name]
        seats_per_pop[pop] = seats_per_pop.get(pop, 0) + 1
    return {
        "worker_index": int(payload.get("worker_index", 0)),
        "deals": len(deal_seeds),
        "hands": len(deal_seeds) * rotations,
        "seconds": round(time.time() - started, 2),
        "seats_per_population": seats_per_pop,
        "hands_per_deal_per_seat": rotations,
        "deal_nets": deal_nets,
        "by_position": by_position,
        "flags": flags_total,
        "preflop_weighted": preflop,
        "rake": rake_total,
    }


def summarize(chunks: Sequence[Mapping[str, Any]], config: CashTableConfig) -> Dict[str, Any]:
    bb = float(config.big_blind)
    pops = sorted({pop for chunk in chunks for pop in chunk["deal_nets"]})
    rows: Dict[str, Dict[str, Any]] = {}
    for pop in pops:
        seats = int(chunks[0]["seats_per_population"][pop])
        per_deal_hands = seats * int(chunks[0]["hands_per_deal_per_seat"])
        # bb won per hand per seat, one sample per deal
        samples = [
            net / bb / per_deal_hands for chunk in chunks for net in chunk["deal_nets"][pop]
        ]
        n = len(samples)
        mean = sum(samples) / n if n else 0.0
        var = sum((x - mean) ** 2 for x in samples) / (n - 1) if n > 1 else 0.0
        ci = 1.96 * math.sqrt(var / n) if n > 1 else float("inf")

        positions: Dict[str, Dict[str, float]] = {}
        for label in position_labels(config.seats):
            hands = sum(chunk["by_position"][pop][label][0] for chunk in chunks)
            net = sum(chunk["by_position"][pop][label][1] for chunk in chunks)
            positions[label] = {
                "hands": hands,
                "bb_per_100": round(100.0 * net / bb / hands, 2) if hands else 0.0,
            }

        flags = {key: sum(chunk["flags"][pop][key] for chunk in chunks) for key in chunks[0]["flags"][pop]}
        weights: Dict[str, float] = {}
        for chunk in chunks:
            for key, value in chunk["preflop_weighted"].get(pop, {}).items():
                weights[key] = weights.get(key, 0.0) + value
        observed = weights.pop("_hands", 0.0) or 1.0
        stats = {key: round(value / observed, 4) for key, value in weights.items()}
        stats["wtsd"] = round(flags["showdown"] / flags["saw_flop"], 4) if flags["saw_flop"] else 0.0
        stats["w_sd"] = round(flags["won_showdown"] / flags["showdown"], 4) if flags["showdown"] else 0.0
        stats["saw_flop"] = round(flags["saw_flop"] / flags["hands"], 4) if flags["hands"] else 0.0

        rows[pop] = {
            "seats": seats,
            "hands": flags["hands"],
            "bb_per_100": round(100.0 * mean, 2),
            "ci95_bb_per_100": round(100.0 * ci, 2),
            "by_position": positions,
            "stats": stats,
        }
    total_hands = sum(int(chunk["hands"]) for chunk in chunks)
    rake = sum(int(chunk["rake"]) for chunk in chunks)
    return {
        "deals": sum(int(chunk["deals"]) for chunk in chunks),
        "hands": total_hands,
        "rake_bb_per_100_hands": round(100.0 * rake / bb / total_hands, 2) if total_hands else 0.0,
        "populations": dict(sorted(rows.items(), key=lambda item: -item[1]["bb_per_100"])),
    }


def format_summary(summary: Mapping[str, Any]) -> str:
    lines = [
        f"{summary['deals']} deals, {summary['hands']} hands, "
        f"rake {summary['rake_bb_per_100_hands']} bb/100 hands",
        f"{'bot':<58} {'seats':>5} {'bb/100':>8} {'±95%':>7} {'VPIP':>5} {'PFR':>5} "
        f"{'3B':>5} {'F3B':>5} {'WTSD':>5} {'W$SD':>5}",
    ]
    for pop, row in summary["populations"].items():
        s = row["stats"]
        lines.append(
            f"{pop[:58]:<58} {row['seats']:>5} {row['bb_per_100']:>8.2f} {row['ci95_bb_per_100']:>7.2f} "
            f"{100*s.get('vpip', 0):>5.1f} {100*s.get('pfr', 0):>5.1f} {100*s.get('three_bet_rate', 0):>5.1f} "
            f"{100*s.get('fold_to_three_bet_rate', 0):>5.1f} {100*s['wtsd']:>5.1f} {100*s['w_sd']:>5.1f}"
        )
    lines.append("")
    labels = list(next(iter(summary["populations"].values()))["by_position"]) if summary["populations"] else []
    lines.append(f"{'bb/100 by position':<58} " + " ".join(f"{label:>7}" for label in labels))
    for pop, row in summary["populations"].items():
        lines.append(
            f"{pop[:58]:<58} " + " ".join(f"{row['by_position'][label]['bb_per_100']:>7.1f}" for label in labels)
        )
    return "\n".join(lines)


def run_table(
    config: Mapping[str, Any],
    named_lineup: Sequence[Mapping[str, Any]],
    library: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Any]:
    """Play ``config['deals']`` deals of one lineup and summarize them."""

    cash = CashTableConfig.from_mapping(config.get("cash"))
    lineup, specs = _expand_named_lineup(list(named_lineup), library)
    seats = sum(lineup.values()) + sum(int(spec.get("count", 1)) for spec in specs)
    if seats != cash.seats:
        raise ValueError(f"named_lineup fills {seats} seats; the table has {cash.seats}")

    deals = int(config.get("deals", 1000))
    workers = max(1, min(int(config.get("workers", 1)), deals))
    seed_start = int(config.get("seed_start", 1))
    seeds = [seed_start + index for index in range(deals)]
    size = math.ceil(deals / workers)
    payloads = [
        {
            "worker_index": index,
            "worker_seed": seed_start * 1000 + index,
            "deal_seeds": seeds[index * size:(index + 1) * size],
            "cash": dict(config.get("cash") or {}),
            "engine_config": dict(config.get("engine") or {}),
            "lineup": lineup,
            "lineup_variants": specs,
            "log_hands": config.get("log_hands"),
        }
        for index in range(workers)
        if seeds[index * size:(index + 1) * size]
    ]

    started = time.time()
    if len(payloads) == 1:
        chunks = [_run_chunk(payloads[0])]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=len(payloads), initializer=_worker_init
        ) as pool:
            chunks = list(pool.map(_run_chunk, payloads))
    summary = summarize(chunks, cash)
    summary["seconds"] = round(time.time() - started, 1)
    summary["lineup"] = [dict(row) for row in named_lineup]
    return summary


PLACEHOLDERS = {"$SUBJECT": "subject_bot", "$BASELINE": "baseline_bot"}


def population_of(bot: str, library: Mapping[str, Mapping[str, Any]]) -> str:
    """The population name a lineup bot reports under."""

    if bot in library:
        return population_for_spec(library[bot])
    return BOT_REGISTRY[bot].population if bot in BOT_REGISTRY else bot


def resolve_placeholders(config: Mapping[str, Any], library: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """Replace ``$SUBJECT``/``$BASELINE`` lineup bots with the config's
    ``subject_bot``/``baseline_bot``, and set ``subject`` to the subject's
    population. A ladder written once with placeholders then evaluates any
    version against any earlier one."""

    resolved = dict(config)
    names = {key: str(config.get(field) or "") for key, field in PLACEHOLDERS.items()}

    def fix(lineup: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
        rows = []
        for row in lineup:
            row = dict(row)
            bot = str(row.get("bot") or "")
            if bot in names:
                if not names[bot]:
                    raise ValueError(f"lineup uses {bot} but the config sets no {PLACEHOLDERS[bot]}")
                row["bot"] = names[bot]
            rows.append(row)
        return rows

    if "tables" in resolved:
        resolved["tables"] = [{**t, "named_lineup": fix(t["named_lineup"])} for t in resolved["tables"]]
    if "named_lineup" in resolved:
        resolved["named_lineup"] = fix(resolved["named_lineup"])
    if names["$SUBJECT"]:
        resolved["subject"] = population_of(names["$SUBJECT"], library)
    if names["$SUBJECT"] and names["$BASELINE"]:
        if population_of(names["$SUBJECT"], library) == population_of(names["$BASELINE"], library):
            raise ValueError(
                "subject_bot and baseline_bot report under the same population name; "
                "give the new bot config its own \"population\""
            )
    return resolved


def run(config: Mapping[str, Any], *, output_root: Path | None = None) -> Dict[str, Any]:
    """Run one table (``named_lineup``) or a suite of tables (``tables``).

    Every table of a suite plays the same deal seeds, so a bot's results on
    different tables, and two bot versions on the same table, face the same
    cards.
    """

    library = _load_bot_library(config, engine_root=ENGINE_ROOT)
    config = resolve_placeholders(config, library)
    started = time.time()
    if "tables" in config:
        tables = {}
        for table in config["tables"]:
            name = str(table["name"])
            table_config = {**config, **{k: v for k, v in table.items() if k in ("deals", "cash")}}
            if config.get("log_hands"):
                table_config["log_hands"] = str(Path(str(config["log_hands"])) / name)
            tables[name] = run_table(table_config, table["named_lineup"], library)
            print(f"[{name}] {tables[name]['hands']} hands in {tables[name]['seconds']} s", flush=True)
        report: Dict[str, Any] = {"tables": tables}
    else:
        report = run_table(config, config.get("named_lineup", []), library)
    report["run_id"] = str(config.get("run_id", "cash"))
    report["seconds"] = round(time.time() - started, 1)
    report["cash"] = CashTableConfig.from_mapping(config.get("cash")).__dict__
    report["metadata"] = dict(config.get("metadata") or {})
    report["subject"] = str(config.get("subject") or "")
    report["subject_bot"] = str(config.get("subject_bot") or "")
    report["baseline_bot"] = str(config.get("baseline_bot") or "")

    if output_root is not None:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = output_root / report["run_id"] / stamp
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "cash_report.json").write_text(json.dumps(report, indent=2))
        report["report_path"] = str(out_dir / "cash_report.json")
    return report


# Typical 6-max 100bb winning-regular ranges, as fractions. A realism check,
# not a goal to tune to: a bot inside every band can still play badly.
REG_STAT_BANDS: Dict[str, tuple[float, float]] = {
    "vpip": (0.22, 0.28),
    "pfr": (0.18, 0.24),
    "three_bet_rate": (0.06, 0.11),
    "fold_to_three_bet_rate": (0.40, 0.60),
    "wtsd": (0.25, 0.32),
    "w_sd": (0.48, 0.56),
}


def realism_scorecard(report: Mapping[str, Any], subject: str) -> str:
    """One row per table: the subject's stats against the regular bands."""

    tables = report["tables"] if "tables" in report else {"table": report}
    keys = list(REG_STAT_BANDS)
    header = f"{'realism: ' + subject:<40} " + " ".join(f"{k[:9]:>11}" for k in keys)
    band = f"{'reg band':<40} " + " ".join(
        f"{f'{100*lo:.0f}-{100*hi:.0f}':>11}" for lo, hi in REG_STAT_BANDS.values()
    )
    lines = [header, band]
    for name, summary in tables.items():
        row = summary["populations"].get(subject)
        if row is None:
            continue
        cells = []
        for key, (lo, hi) in REG_STAT_BANDS.items():
            value = float(row["stats"].get(key, 0.0))
            mark = "ok" if lo <= value <= hi else ("lo" if value < lo else "HI")
            cells.append(f"{100 * value:>8.1f} {mark:>2}")
        lines.append(f"{name:<40} " + " ".join(cells))
    return "\n".join(lines)


def format_report(report: Mapping[str, Any]) -> str:
    if "tables" not in report:
        text = format_summary(report)
    else:
        blocks = []
        for name, summary in report["tables"].items():
            blocks.append(f"=== {name} ===\n" + format_summary(summary))
        text = "\n\n".join(blocks)
    subject = str(report.get("subject") or "")
    if subject:
        text += "\n\n" + realism_scorecard(report, subject)
        if "tables" in report:
            text += "\n\n" + subject_overview(report, subject)
    return text


def subject_overview(report: Mapping[str, Any], subject: str) -> str:
    lines = [f"{subject} by table: bb/100 (±95%) and the best other bot"]
    for name, summary in report["tables"].items():
        pops = summary["populations"]
        row = pops.get(subject)
        if row is None:
            continue
        others = {pop: r["bb_per_100"] for pop, r in pops.items() if pop != subject}
        best = max(others, key=others.get) if others else "-"
        lines.append(
            f"  {name:<28} {row['bb_per_100']:>8.1f} (±{row['ci95_bb_per_100']:.1f})"
            f"   top other: {best[:40]} {others.get(best, 0):.1f}"
        )
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--deals", type=int, help="override the config's deal count")
    parser.add_argument("--workers", type=int, help="override the config's worker count")
    parser.add_argument("--subject", help="bot to evaluate: fills $SUBJECT seats")
    parser.add_argument("--baseline", help="earlier version to compare: fills $BASELINE seats")
    parser.add_argument("--run-id", help="override the config's run_id")
    parser.add_argument("--tables", help="comma-separated table names to run from a suite")
    parser.add_argument("--no-write", action="store_true", help="print only, write no report")
    parser.add_argument("--log-hands", help="directory for every hand's events as JSONL (one file per worker and table)")
    args = parser.parse_args(argv)
    path = Path(args.config)
    if not path.is_absolute():
        path = ENGINE_ROOT / path
    config = json.loads(path.read_text())
    if args.deals:
        config["deals"] = args.deals
    if args.workers:
        config["workers"] = args.workers
    if args.subject:
        config["subject_bot"] = args.subject
    if args.baseline:
        config["baseline_bot"] = args.baseline
    if args.run_id:
        config["run_id"] = args.run_id
    if args.log_hands:
        config["log_hands"] = args.log_hands
    parser_tables = args.tables.split(",") if args.tables else None
    if parser_tables and "tables" in config:
        config["tables"] = [t for t in config["tables"] if t["name"] in parser_tables]
    report = run(config, output_root=None if args.no_write else ENGINE_ROOT / "runs")
    print(format_report(report))
    print(f"\n{report['seconds']} s" + (f"  report: {report['report_path']}" if "report_path" in report else ""))


if __name__ == "__main__":
    main()
