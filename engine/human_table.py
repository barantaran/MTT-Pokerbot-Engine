"""Play the cash bots yourself: one human seat at a 6-max table, in a browser.

    python -m engine.human_table                      # 5 x conf_cash_reg_v33, http://127.0.0.1:8765
    python -m engine.human_table --lineup conf_cash_reg_v24:3,tight_equity:1,aggressive_equity:1

The table is the ladder's cash table (``engine.cash_session``): blinds 50/100
chips, every hand starts at ``stack_bb`` big blinds, the button moves one seat
a hand. The bots keep their memory and the table its public stats for the
whole session, so they read you as you play, from your actions only. A
resumed session folder replays its hands into those stats first, so the
bots still know you after a restart.

The page only ever gets what a player at a real table would see: your cards,
the board, the actions, and the cards shown at showdown. The bots' reasoning
(``tool_event``) and mucked cards stay in the session's files.

Every hand is written to ``<out>/``:

- ``hands.jsonl`` - the ladder's hand-log format, so ``engine.solver_check
  --hands <out> --population hero`` and the scratch analysis scripts read it;
- ``hands.txt`` - PokerStars-format hand histories, for a tracker or GTO Wizard;
- ``tags.jsonl`` - the tags and notes you put on hands (the last row of a
  hand wins); ``/export/hands.txt?tag=x`` serves the tagged hands only;
- ``grades/`` - solver grades of hands, asked for with the page's "Grade with
  solver" button (``engine.trainer_grade``; needs the local GTOpen server).

Offline practice only: it never connects to a poker site.
"""

from __future__ import annotations

import argparse
import json
import queue
import random
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

from engine.cash_session import (
    ENGINE_ROOT,
    CashTableConfig,
    new_cash_table,
    play_cash_hand,
    position_labels,
)
from engine.fixed_bot_mtt_evaluation import _build_bots, _expand_named_lineup, _load_bot_library
from engine.phase22_small_mtt_engine_simulation import _engine_overrides, temporary_engine_config
from engine.trainer_grade import Grader

HERO = "Hero"
HERO_POPULATION = "hero"
UI_FILE = Path(__file__).with_name("human_table.html")
HH_ID_BASE = 2_600_000_000
RANK_WORDS = {
    "High Card": "high card", "Pair": "a pair", "Two Pair": "two pair",
    "Three of a Kind": "three of a kind", "Straight": "a straight", "Flush": "a flush",
    "Full House": "a full house", "Four of a Kind": "four of a kind",
    "Straight Flush": "a straight flush", "Royal Flush": "a royal flush",
}


# --------------------------------------------------------------------------- hand walk


def walk_hand(events: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Replay a hand's events into table state and readable action lines.

    Works on a finished hand and on one still being played. Amounts in chips.
    """

    players: List[Dict[str, Any]] = []
    by_name: Dict[str, Dict[str, Any]] = {}
    board: List[str] = []
    street = "preflop"
    top = 0  # highest bet this street
    lines: List[Tuple[str, str, Dict[str, Any]]] = []  # (street, kind, data)
    awards: Dict[str, int] = {}
    shown: Dict[str, Dict[str, Any]] = {}
    rake = 0
    for event in events:
        kind = event.get("type")
        if kind == "hand_start":
            for row in event.get("players", []):
                p = {
                    "name": str(row["name"]), "seat": int(row["seat"]), "start": int(row["stack"]),
                    "stack": int(row["stack"]), "street_bet": 0, "total": 0, "folded": False,
                    "fold_street": None, "cards": None, "all_in": False,
                }
                players.append(p)
                by_name[p["name"]] = p
        elif kind == "post_blind":
            p = by_name[str(event["player"])]
            amount = int(event.get("amount", 0) or 0)
            _put(p, amount)
            top = max(top, p["street_bet"])
            lines.append((street, "blind", {"player": p["name"], "blind": event.get("blind"), "amount": amount}))
        elif kind == "deal":
            by_name[str(event["player"])]["cards"] = list(event.get("cards") or [])
        elif kind == "board":
            board.extend(event.get("cards") or [])
            street = {3: "flop", 4: "turn", 5: "river"}.get(len(board), street)
            for p in players:
                p["street_bet"] = 0
            top = 0
            lines.append((street, "board", {"cards": list(board)}))
        elif kind == "action":
            p = by_name[str(event["player"])]
            action = str(event.get("action"))
            amount = int(event.get("amount", 0) or 0)
            to_call = int(event.get("call_amount", 0) or 0)
            if action == "fold":
                p["folded"], p["fold_street"] = True, street
                lines.append((street, "fold", {"player": p["name"]}))
                continue
            before_top = top
            _put(p, amount)
            if action in ("call", "check") and amount == 0:
                lines.append((street, "check", {"player": p["name"]}))
            elif action == "call" or p["street_bet"] <= before_top:
                lines.append((street, "call", {"player": p["name"], "amount": amount, "all_in": p["all_in"]}))
            elif before_top == 0 and to_call == 0:
                top = p["street_bet"]
                lines.append((street, "bet", {"player": p["name"], "amount": amount, "all_in": p["all_in"]}))
            else:
                top = p["street_bet"]
                lines.append((street, "raise", {
                    "player": p["name"], "by": p["street_bet"] - before_top, "to": p["street_bet"],
                    "all_in": p["all_in"],
                }))
        elif kind == "showdown":
            shown[str(event["player"])] = {"cards": list(event.get("cards") or []), "rank": event.get("rank_class")}
        elif kind == "award_pot":
            name = str(event["player"])
            awards[name] = awards.get(name, 0) + int(event.get("amount", 0) or 0)
        elif kind == "rake":
            rake += int(event.get("amount", 0) or 0)

    totals = sorted((p["total"] for p in players), reverse=True)
    uncalled_to, uncalled = None, 0
    if len(totals) > 1 and totals[0] > totals[1]:
        uncalled = totals[0] - totals[1]
        uncalled_to = next(p["name"] for p in players if p["total"] == totals[0])
    pot = sum(p["total"] for p in players)
    return {
        "players": players,
        "board": board,
        "street": street,
        "top": top,
        "lines": lines,
        "awards": awards,
        "shown": shown,
        "rake": rake,
        "pot": pot,
        "uncalled": uncalled,
        "uncalled_to": uncalled_to,
        "finished": bool(events) and events[-1].get("type") == "hand_end",
    }


def _put(p: Dict[str, Any], amount: int) -> None:
    p["stack"] -= amount
    p["street_bet"] += amount
    p["total"] += amount
    if p["stack"] <= 0:
        p["all_in"] = True


# --------------------------------------------------------------------------- hand history


def hand_history(
    record: Mapping[str, Any],
    *,
    aliases: Mapping[str, str],
    hero: str = HERO,
    big_blind_dollars: float = 1.0,
    table_name: str = "Trainer",
) -> str:
    """One hand in PokerStars text format, as trackers and GTO Wizard import it."""

    events = record["events"]
    state = walk_hand(events)
    chips_bb = float(record.get("big_blind", 100))
    unit = big_blind_dollars / chips_bb

    def money(chips: float) -> str:
        value = round(chips * unit, 2)
        return f"${int(value)}" if value == int(value) else f"${value:.2f}"

    def nick(name: str) -> str:
        return aliases.get(name, name)

    start = next(e for e in events if e.get("type") == "hand_start")
    blinds = start.get("blinds", {})
    seat_no = {p["name"]: int(record.get("phys_seat", {}).get(p["name"], p["seat"])) + 1 for p in state["players"]}
    button = start.get("button_player")
    when = record.get("played_at") or datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    out = [
        f"PokerStars Hand #{HH_ID_BASE + int(record.get('hand_no', 0))}:  Hold'em No Limit "
        f"({money(blinds.get('small', 0))}/{money(blinds.get('big', 0))} USD) - {when} ET",
        f"Table '{table_name}' {len(state['players'])}-max Seat #{seat_no[button]} is the button",
    ]
    for p in sorted(state["players"], key=lambda row: seat_no[row["name"]]):
        out.append(f"Seat {seat_no[p['name']]}: {nick(p['name'])} ({money(p['start'])} in chips)")
    names = {"small": "small blind", "big": "big blind"}
    header_done = False
    board: List[str] = []
    for street, kind, data in state["lines"]:
        if kind == "blind":
            out.append(f"{nick(data['player'])}: posts {names.get(data['blind'], 'blind')} {money(data['amount'])}")
            continue
        if not header_done:
            out.append("*** HOLE CARDS ***")
            hero_cards = next((p["cards"] for p in state["players"] if p["name"] == hero), None)
            if hero_cards:
                out.append(f"Dealt to {nick(hero)} [{' '.join(hero_cards)}]")
            header_done = True
        if kind == "board":
            old, board = board, data["cards"]
            title = {3: "FLOP", 4: "TURN", 5: "RIVER"}[len(board)]
            out.append(
                f"*** FLOP *** [{' '.join(board)}]" if len(board) == 3
                else f"*** {title} *** [{' '.join(old)}] [{board[-1]}]"
            )
            continue
        who = nick(data["player"])
        allin = " and is all-in" if data.get("all_in") else ""
        if kind == "fold":
            out.append(f"{who}: folds")
        elif kind == "check":
            out.append(f"{who}: checks")
        elif kind == "call":
            out.append(f"{who}: calls {money(data['amount'])}{allin}")
        elif kind == "bet":
            out.append(f"{who}: bets {money(data['amount'])}{allin}")
        elif kind == "raise":
            out.append(f"{who}: raises {money(data['by'])} to {money(data['to'])}{allin}")
    if not header_done:
        out.append("*** HOLE CARDS ***")
    if state["uncalled"]:
        out.append(f"Uncalled bet ({money(state['uncalled'])}) returned to {nick(state['uncalled_to'])}")
    collected = dict(state["awards"])
    if state["uncalled_to"] in collected:
        collected[state["uncalled_to"]] -= state["uncalled"]
    if state["shown"]:
        out.append("*** SHOW DOWN ***")
        for name, row in state["shown"].items():
            out.append(f"{nick(name)}: shows [{' '.join(row['cards'])}] ({RANK_WORDS.get(row['rank'], row['rank'])})")
    for name, amount in collected.items():
        if amount > 0:
            out.append(f"{nick(name)} collected {money(amount)} from pot")
    out.append("*** SUMMARY ***")
    out.append(f"Total pot {money(state['pot'] - state['uncalled'])} | Rake {money(state['rake'])}")
    if state["board"]:
        out.append(f"Board [{' '.join(state['board'])}]")
    role = {button: " (button)"}
    if len(state["players"]) > 2:
        sb = next((d["player"] for s, k, d in state["lines"] if k == "blind" and d["blind"] == "small"), None)
        bb = next((d["player"] for s, k, d in state["lines"] if k == "blind" and d["blind"] == "big"), None)
        role.update({sb: " (small blind)", bb: " (big blind)"})
    else:
        bb = next((d["player"] for s, k, d in state["lines"] if k == "blind" and d["blind"] == "big"), None)
        role.update({bb: " (big blind)"})
    when_folded = {"preflop": "before Flop", "flop": "on the Flop", "turn": "on the Turn", "river": "on the River"}
    for p in sorted(state["players"], key=lambda row: seat_no[row["name"]]):
        name = p["name"]
        text = f"Seat {seat_no[name]}: {nick(name)}{role.get(name, '')}"
        won = collected.get(name, 0)
        if p["folded"]:
            text += f" folded {when_folded[p['fold_street']]}"
            if p["fold_street"] == "preflop" and p["total"] == 0:
                text += " (didn't bet)"
        elif name in state["shown"]:
            row = state["shown"][name]
            rank = RANK_WORDS.get(row["rank"], row["rank"])
            text += f" showed [{' '.join(row['cards'])}] and " + (f"won ({money(won)}) with {rank}" if won > 0 else f"lost with {rank}")
        elif won > 0:
            text += f" collected ({money(won)})"
        out.append(text)
    return "\n".join(out) + "\n\n\n"


# --------------------------------------------------------------------------- the human seat


class HumanSeat:
    """A seat whose decisions come from the browser."""

    def __init__(self, session: "TrainerSession", name: str = HERO):
        self.name = name
        self.session = session

    def get_action(self, game_state: Dict[str, Any]) -> Tuple[str, int]:
        call = int(game_state.get("call_amount", 0) or 0)
        current = int(game_state.get("current_bet", 0) or 0)
        stack = int(game_state.get("stack_size", 0) or 0)
        min_raise = int(game_state.get("min_raise", 0) or 0)
        top = current + call
        decision = {
            "call": min(call, stack),
            "current_bet": current,
            "stack": stack,
            "top": top,
            "can_raise": stack > call,
            "min_to": min(top + min_raise, current + stack),
            "max_to": current + stack,
            "pot": int(game_state.get("pot_size", 0) or 0),
        }
        answer = self.session.wait_for_hero(decision)
        if answer is None:
            return "fold", 0
        action, to = answer
        if action == "fold":
            return ("fold", 0) if call > 0 else ("call", 0)
        if action in ("check", "call") or not decision["can_raise"]:
            return "call", 0
        to = max(decision["min_to"], min(int(to), decision["max_to"]))
        return "raise", to - top


class PacedBot:
    """A bot that waits a moment before acting, so a person can follow the hand."""

    def __init__(self, bot: Any, delay: float, stopped: threading.Event):
        self.bot = bot
        self.name = bot.name
        self.delay = delay
        self.stopped = stopped

    def get_action(self, game_state: Dict[str, Any]) -> Any:
        started = time.time()
        action = self.bot.get_action(game_state)
        self.stopped.wait(max(0.0, self.delay - (time.time() - started)))
        return action

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.bot, attr)


# --------------------------------------------------------------------------- session


class TrainerSession:
    """Runs hands on a background thread; the web handler reads and steers it."""

    def __init__(
        self,
        *,
        lineup: Sequence[Mapping[str, Any]],
        library: Mapping[str, Mapping[str, Any]],
        cash: CashTableConfig,
        engine_config: Mapping[str, Any],
        out_dir: Path,
        big_blind_dollars: float = 1.0,
        seed: Optional[int] = None,
        bot_delay: float = 0.0,
    ):
        self.bot_delay = float(bot_delay)
        self.cash = cash
        self.engine_config = dict(engine_config)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.big_blind_dollars = big_blind_dollars
        self.rng = random.Random(seed)
        self.lock = threading.Lock()
        self.answers: "queue.Queue[Optional[Tuple[str, int]]]" = queue.Queue()
        self.next_hand = threading.Event()
        self.stopped = threading.Event()
        self.decision: Optional[Dict[str, Any]] = None
        self.table = new_cash_table(cash)
        self.hand_no = 0
        self.records: List[Dict[str, Any]] = []
        self.tags: Dict[int, Dict[str, Any]] = {}
        self.error: Optional[str] = None
        self.hero_net = 0
        # drill: "normal" (the button moves), "seat" (you always sit at drill_position)
        # or "replay" (the queued hands' cards, board and seat come back, one by one)
        self.drill: Dict[str, Any] = {"mode": "normal", "position": "", "queue": []}
        self.on_finish: Optional[Any] = None  # called with each finished hand's record
        self.lineup_rows, self.lineup_specs = _expand_named_lineup(list(lineup), library)
        seats = sum(self.lineup_rows.values()) + sum(int(s.get("count", 1)) for s in self.lineup_specs)
        if seats != cash.seats - 1:
            raise ValueError(f"lineup fills {seats} bot seats; a {cash.seats}-seat table needs {cash.seats - 1}")
        self._load_existing()
        self.thread = threading.Thread(target=self._run, name="human-table", daemon=True)

    # files ---------------------------------------------------------------
    def _load_existing(self) -> None:
        """Resume a session folder: keep numbering, net and tags, and the
        table's public stats, so the bots still read you after a restart.

        The saved hands are replayed into the stats tracker under their
        session hand number (the table's own hand ids restart at 1 with each
        run), and the table numbers new hands after them."""

        path = self.out_dir / "hands.jsonl"
        if path.exists():
            for line in path.open():
                if line.strip():
                    row = json.loads(line)
                    self.records.append(row)
                    self.hand_no = max(self.hand_no, int(row.get("hand_no", 0)))
                    self.hero_net += int(row.get("hero_net", 0))
                    for event in row.get("events") or []:
                        self.table.stats_tracker.observe_event(dict(event, hand_id=int(row.get("hand_no", 0))))
            self.table.hand_id = self.hand_no
        tags = self.out_dir / "tags.jsonl"
        if tags.exists():
            for line in tags.open():
                if line.strip():
                    row = json.loads(line)
                    self.tags[int(row["hand_no"])] = row

    def start(self) -> None:
        self.thread.start()

    # game thread -----------------------------------------------------------
    def _run(self) -> None:
        try:
            with temporary_engine_config(_engine_overrides(self.engine_config)):
                bots, population = _build_bots(self.lineup_rows, self.engine_config, self.lineup_specs)
                self.population = dict(population)
                self.population[HERO] = HERO_POPULATION
                hero = HumanSeat(self)
                if self.bot_delay > 0:
                    bots = [PacedBot(bot, self.bot_delay, self.stopped) for bot in bots]
                self.order = [hero] + list(bots)  # physical seats 0..5, hero at 0
                self.aliases = {HERO: HERO}
                self.aliases.update({bot.name: f"Bot{i}" for i, bot in enumerate(bots, start=1)})
                labels = position_labels(self.cash.seats)
                while not self.stopped.is_set():
                    self.hand_no += 1
                    shift, deck_seed, drill = self._next_deal(labels)
                    seated = self.order[shift:] + self.order[:shift]
                    self.current = {
                        "hand_no": self.hand_no,
                        "deal_seed": deck_seed,
                        "drill": drill,
                        "phys_seat": {b.name: self.order.index(b) for b in seated},
                        "positions": {b.name: labels[i] for i, b in enumerate(seated)},
                        "events": None,
                    }
                    self.table.live_events = []
                    nets, events = play_cash_hand(self.table, seated, self.cash, deck_seed)
                    if self.stopped.is_set() and self._hero_quit_midhand:
                        break
                    self._finish_hand(seated, nets, events, labels)
                    self.next_hand.clear()
                    while not self.next_hand.wait(0.25):
                        if self.stopped.is_set():
                            return
        except Exception as exc:  # shown on the page; the session is over
            self.error = f"{type(exc).__name__}: {exc}"
            raise

    _hero_quit_midhand = False

    def _next_deal(self, labels: Sequence[str]) -> Tuple[int, int, str]:
        """Seat shift, deck seed and drill label of the next hand. The hero sits
        at physical seat 0, so a shift puts them at labels[(seats - shift) % seats]."""

        seats = self.cash.seats
        with self.lock:
            mode, position, queue_ = self.drill["mode"], self.drill["position"], self.drill["queue"]
            if mode == "replay":
                while queue_:
                    source = next((r for r in self.records if int(r["hand_no"]) == queue_[0]), None)
                    queue_.pop(0)
                    hero = next((s for s in (source or {}).get("seats", []) if s["name"] == HERO), None)
                    if hero and hero["position"] in labels:
                        if not queue_:
                            self.drill["mode"] = "normal"
                        shift = (seats - labels.index(hero["position"])) % seats
                        return shift, int(source["deal_seed"]), f"replay #{source['hand_no']}"
                self.drill["mode"] = "normal"
            elif mode == "seat" and position in labels:
                shift = (seats - labels.index(position)) % seats
                return shift, self.rng.getrandbits(63), f"seat {position}"
        return self.hand_no % seats, self.rng.getrandbits(63), ""

    def set_drill(self, mode: str, position: str = "", hands: Sequence[int] = ()) -> Dict[str, Any]:
        """Change the drill from the next hand on."""

        labels = position_labels(self.cash.seats)
        with self.lock:
            known = {int(r["hand_no"]) for r in self.records}
            if mode == "seat" and position in labels:
                self.drill = {"mode": "seat", "position": position, "queue": []}
            elif mode == "replay":
                queue_ = [int(n) for n in hands if int(n) in known]
                self.drill = {"mode": "replay" if queue_ else "normal", "position": "", "queue": queue_}
            else:
                self.drill = {"mode": "normal", "position": "", "queue": []}
            return self.drill_view()

    def drill_view(self) -> Dict[str, Any]:
        return {"mode": self.drill["mode"], "position": self.drill["position"], "left": len(self.drill["queue"])}

    def _finish_hand(self, seated: Sequence[Any], nets: Sequence[int], events: List[Dict[str, Any]], labels: Sequence[str]) -> None:
        hero_net = next(net for bot, net in zip(seated, nets) if bot.name == HERO)
        record = {
            "hand_no": self.hand_no,
            "played_at": datetime.now().strftime("%Y/%m/%d %H:%M:%S"),
            "deal_seed": self.current["deal_seed"],
            "rotation": 0,
            **({"drill": self.current["drill"]} if self.current.get("drill") else {}),
            "big_blind": self.cash.big_blind,
            "seats": [
                {"name": b.name, "population": self.population[b.name], "position": labels[i]}
                for i, b in enumerate(seated)
            ],
            "phys_seat": self.current["phys_seat"],
            "aliases": self.aliases,
            "nets": list(nets),
            "hero_net": hero_net,
            "events": events,
        }
        text = hand_history(record, aliases=self.aliases, big_blind_dollars=self.big_blind_dollars)
        with self.lock:
            self.current["events"] = events
            self.records.append(record)
            self.hero_net += hero_net
            with (self.out_dir / "hands.jsonl").open("a") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
            with (self.out_dir / "hands.txt").open("a") as fh:
                fh.write(text)
        if self.on_finish is not None:
            try:
                self.on_finish(record)
            except Exception:  # a grading hiccup must not stop the table
                pass

    def wait_for_hero(self, decision: Dict[str, Any]) -> Optional[Tuple[str, int]]:
        with self.lock:
            self.decision = decision
        while True:
            try:
                answer = self.answers.get(timeout=0.25)
                break
            except queue.Empty:
                if self.stopped.is_set():
                    self._hero_quit_midhand = True
                    answer = None
                    break
        with self.lock:
            self.decision = None
        return answer

    # web side ---------------------------------------------------------------
    def act(self, action: str, to_bb: float = 0.0) -> str:
        with self.lock:
            if self.decision is None:
                return "not your turn"
        if action not in ("fold", "check", "call", "raise"):
            return f"unknown action {action!r}"
        self.answers.put((action, int(round(float(to_bb) * self.cash.big_blind))))
        return "ok"

    def deal_next(self) -> None:
        self.next_hand.set()

    def stop(self) -> None:
        self.stopped.set()

    def tag(self, hand_no: int, tags: Sequence[str], note: str = "") -> Dict[str, Any]:
        row = {
            "hand_no": int(hand_no),
            "tags": sorted({str(t).strip() for t in tags if str(t).strip()}),
            "note": str(note or ""),
            "at": datetime.now().isoformat(timespec="seconds"),
        }
        with self.lock:
            self.tags[int(hand_no)] = row
            with (self.out_dir / "tags.jsonl").open("a") as fh:
                fh.write(json.dumps(row) + "\n")
        return row

    def view(self) -> Dict[str, Any]:
        """What the page may see: nothing a player at the table could not."""

        bb = float(self.cash.big_blind)
        with self.lock:
            current = getattr(self, "current", None)
            decision = dict(self.decision) if self.decision else None
            hands = len(self.records)
            net = self.hero_net
            error = self.error
        session = {
            "hands": hands,
            "net_bb": round(net / bb, 2),
            "bb100": round(100.0 * net / bb / hands, 1) if hands else 0.0,
            "out_dir": str(self.out_dir),
            "error": error,
            "bots": sorted({pop for name, pop in (getattr(self, "population", None) or {}).items() if name != HERO}),
            "drill": self.drill_view(),
        }
        if current is None:
            return {"session": session, "hand": None, "decision": None}
        events = current["events"] if current["events"] is not None else list(getattr(self.table, "live_events", []) or [])
        state = walk_hand(events)
        finished = current["events"] is not None
        seats = []
        for p in state["players"]:
            name = p["name"]
            cards = None
            if name == HERO:
                cards = p["cards"]
            elif name in state["shown"]:
                cards = state["shown"][name]["cards"]
            seats.append({
                "seat": current["phys_seat"].get(name, p["seat"]),
                "name": self.aliases.get(name, name),
                "hero": name == HERO,
                "position": current["positions"].get(name, ""),
                "stack_bb": round(p["stack"] / bb, 2),
                "bet_bb": round(p["street_bet"] / bb, 2),
                "folded": p["folded"],
                "all_in": p["all_in"],
                "cards": cards,
                "won_bb": round(state["awards"].get(name, 0) / bb, 2) if finished else 0,
            })
        lines = [_line_text(street, kind, data, self.aliases, bb) for street, kind, data in state["lines"]]
        hand = {
            "no": current["hand_no"],
            "board": state["board"],
            "pot_bb": round(state["pot"] / bb, 2),
            "seats": sorted(seats, key=lambda row: row["seat"]),
            "log": lines,
            "finished": finished,
            "hero_net_bb": round(next((r["hero_net"] for r in reversed(self.records) if r["hand_no"] == current["hand_no"]), 0) / bb, 2) if finished else None,
            "tags": self.tags.get(current["hand_no"]),
        }
        if decision:
            decision = {key: round(value / bb, 2) if isinstance(value, int) and key != "can_raise" else value for key, value in decision.items()}
        return {"session": session, "hand": hand, "decision": decision}

    def hand_list(self, tag: Optional[str] = None) -> List[Dict[str, Any]]:
        bb = float(self.cash.big_blind)
        rows = []
        with self.lock:
            records = list(self.records)
            tags = dict(self.tags)
        for record in records:
            no = int(record["hand_no"])
            row_tags = tags.get(no, {})
            if tag and tag not in row_tags.get("tags", []):
                continue
            hero_seat = next((s for s in record["seats"] if s["name"] == HERO), {})
            cards = next((e["cards"] for e in record["events"] if e.get("type") == "deal" and e.get("player") == HERO), [])
            board = [c for e in record["events"] if e.get("type") == "board" for c in e.get("cards", [])]
            rows.append({
                "no": no, "position": hero_seat.get("position", ""), "cards": cards, "board": board,
                "net_bb": round(int(record.get("hero_net", 0)) / bb, 2),
                "tags": row_tags.get("tags", []), "note": row_tags.get("note", ""),
                "drill": record.get("drill", ""),
            })
        return rows

    def record(self, hand_no: int) -> Optional[Dict[str, Any]]:
        with self.lock:
            return next((r for r in self.records if int(r["hand_no"]) == hand_no), None)

    def history_text(self, hand_no: Optional[int] = None, tag: Optional[str] = None) -> str:
        with self.lock:
            records = list(self.records)
            tags = dict(self.tags)
        parts = []
        for record in records:
            no = int(record["hand_no"])
            if hand_no is not None and no != hand_no:
                continue
            if tag and tag not in tags.get(no, {}).get("tags", []):
                continue
            parts.append(hand_history(record, aliases=record.get("aliases") or self.aliases, big_blind_dollars=self.big_blind_dollars))
        return "".join(parts)


def _line_text(street: str, kind: str, data: Mapping[str, Any], aliases: Mapping[str, str], bb: float) -> str:
    def b(chips: float) -> str:
        return f"{chips / bb:g}bb"

    if kind == "board":
        return f"— {street.upper()} {' '.join(data['cards'])}"
    who = aliases.get(data.get("player"), data.get("player"))
    allin = " all-in" if data.get("all_in") else ""
    return {
        "blind": lambda: f"{who} posts {b(data['amount'])}",
        "fold": lambda: f"{who} folds",
        "check": lambda: f"{who} checks",
        "call": lambda: f"{who} calls {b(data['amount'])}{allin}",
        "bet": lambda: f"{who} bets {b(data['amount'])}{allin}",
        "raise": lambda: f"{who} raises to {b(data['to'])}{allin}",
    }[kind]()


# --------------------------------------------------------------------------- web


def make_handler(session: TrainerSession, grader: Optional[Grader] = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: Any) -> None:  # quiet
            pass

        def _send(self, body: bytes, kind: str = "application/json", status: int = 200, extra: Optional[Dict[str, str]] = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for key, value in (extra or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, payload: Any, status: int = 200) -> None:
            self._send(json.dumps(payload).encode(), status=status)

        def do_GET(self) -> None:
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            if url.path in ("/", "/index.html"):
                self._send(UI_FILE.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._json(session.view())
            elif url.path == "/api/hands":
                rows = session.hand_list(query.get("tag"))
                if grader is not None:
                    losses = grader.losses()
                    for row in rows:
                        row["solver_loss_bb"] = losses.get(row["no"])
                self._json(rows)
            elif url.path == "/api/grading":
                self._json(grader.summary() if grader is not None else {"off": True})
            elif url.path == "/api/hand":
                no = int(query.get("no", 0))
                self._json({"text": session.history_text(hand_no=no), "tags": session.tags.get(no)})
            elif url.path == "/api/grade":
                if grader is None:
                    self._json({"status": "error", "message": "grading is off"})
                else:
                    self._json(grader.status(int(query.get("no", 0))))
            elif url.path == "/export/hands.txt":
                name = f"hands_{query['tag']}.txt" if query.get("tag") else "hands.txt"
                self._send(
                    session.history_text(tag=query.get("tag")).encode(), "text/plain; charset=utf-8",
                    extra={"Content-Disposition": f'attachment; filename="{name}"'},
                )
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0) or 0)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._json({"error": "bad json"}, 400)
                return
            path = urlparse(self.path).path
            if path == "/api/action":
                result = session.act(str(body.get("action", "")), float(body.get("to_bb", 0) or 0))
                self._json({"result": result}, 200 if result == "ok" else 409)
            elif path == "/api/next":
                session.deal_next()
                self._json({"result": "ok"})
            elif path == "/api/tag":
                self._json(session.tag(int(body["hand_no"]), body.get("tags") or [], body.get("note") or ""))
            elif path == "/api/grade":
                record = session.record(int(body.get("hand_no", 0)))
                if grader is None:
                    self._json({"status": "error", "message": "grading is off"})
                elif record is None:
                    self._json({"status": "error", "message": "no such finished hand"}, 404)
                else:
                    self._json(grader.request(record))
            elif path == "/api/grade_all":
                if grader is None:
                    self._json({"status": "error", "message": "grading is off"})
                else:
                    with session.lock:
                        records = list(session.records)
                    self._json(grader.request_many(records))
            elif path == "/api/autograde":
                if grader is None:
                    self._json({"status": "error", "message": "grading is off"})
                else:
                    grader.set_auto(bool(body.get("on")))
                    self._json(grader.summary())
            elif path == "/api/drill":
                hands = list(body.get("hands") or [])
                if body.get("mode") == "replay" and body.get("source") == "mistakes" and grader is not None:
                    hands = grader.mistake_hands(min_loss_bb=float(body.get("min_loss_bb", 1.0)))
                self._json(session.set_drill(str(body.get("mode", "normal")), str(body.get("position", "")), hands))
            elif path == "/api/quit":
                session.stop()
                self._json({"result": "stopped"})
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def parse_lineup(text: str) -> List[Dict[str, Any]]:
    rows = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        bot, _, count = part.partition(":")
        rows.append({"bot": bot.strip(), "count": int(count or 1)})
    return rows


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lineup", default="conf_cash_reg_v33:5", help="bot:count,... filling the other seats")
    parser.add_argument("--config", default="configs/cash/cash_ladder.json", help="cash and engine settings are read from it")
    parser.add_argument("--out", help="session folder (default runs/human/<time>); an existing one is resumed")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--hh-big-blind", type=float, default=1.0, help="big blind in dollars in hands.txt")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--bot-delay", type=float, default=0.8, help="seconds a bot takes at least to act")
    parser.add_argument("--solver", default="http://127.0.0.1:3737", help="GTOpen server for hand grades ('off' to hide grading)")
    parser.add_argument("--auto-grade", action="store_true", help="grade every hand when it ends (also a switch on the page)")
    parser.add_argument("--gtopen", help="GTOpen folder, if not ~/poker-ai/GTOpen")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ENGINE_ROOT / config_path
    config = json.loads(config_path.read_text())
    library = _load_bot_library(config, engine_root=ENGINE_ROOT)
    out = Path(args.out) if args.out else ENGINE_ROOT / "runs" / "human" / datetime.now().strftime("%Y%m%d_%H%M%S")
    session = TrainerSession(
        lineup=parse_lineup(args.lineup),
        library=library,
        cash=CashTableConfig.from_mapping(config.get("cash")),
        engine_config=config.get("engine") or {},
        out_dir=out,
        big_blind_dollars=args.hh_big_blind,
        seed=args.seed,
        bot_delay=args.bot_delay,
    )
    session.start()
    grader = None if args.solver == "off" else Grader(out, server=args.solver, gtopen=Path(args.gtopen) if args.gtopen else None)
    if grader is not None:
        if args.auto_grade:
            grader.set_auto(True)
        session.on_finish = grader.on_finish
    server = ThreadingHTTPServer((args.host, args.port), make_handler(session, grader))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True).start()
    print(f"Table at http://{args.host}:{args.port}  (session folder {out})", flush=True)
    try:
        while not session.stopped.wait(0.5):
            if session.error:
                print(f"Session error: {session.error}", flush=True)
                break
    except KeyboardInterrupt:
        session.stop()
    time.sleep(0.6)  # let the page see the stop
    server.shutdown()
    print(f"Stopped. {len(session.records)} hands in {out}", flush=True)


if __name__ == "__main__":
    main()
