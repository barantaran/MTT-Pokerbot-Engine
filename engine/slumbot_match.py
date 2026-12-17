"""Play a house bot against Slumbot (slumbot.com) through its public HTTP API.

Heads-up no-limit, blinds 50/100, 200bb stacks (Slumbot's fixed format). The hand
is run by our own engine Table so the bot sees exactly the game state it sees at
our tables; Slumbot sits in a proxy seat, and a scripted deck deals Slumbot's
cards. Slumbot's reported winnings are the result of record; the engine's own
net is kept as a consistency check.

    python -m engine.slumbot_match --bot conf_cash_reg_v24 --hands 1000 --out runs/slumbot/v24

Every hand is appended to OUT/hands.jsonl, so a stopped run resumes where it left.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import urllib.error
import urllib.request
from treys import Card

import engine.table as table_module
from engine.cash_session import CashTableConfig, new_cash_table, play_cash_hand
from engine.human_table import ENGINE_ROOT, _build_bots, _expand_named_lineup, _load_bot_library, parse_lineup
from engine.phase22_small_mtt_engine_simulation import _engine_overrides, temporary_engine_config

API = "https://slumbot.com/api"
SLUMBOT = "slumbot"
STACK_BB = 200.0


class SlumbotError(RuntimeError):
    pass


class SlumbotClient:
    def __init__(self, pause: float = 0.0):
        self.token: Optional[str] = None
        self.pause = pause

    def _post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        for attempt in range(6):
            try:
                request = urllib.request.Request(
                    f"{API}/{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(request, timeout=30) as reply:
                    data = json.loads(reply.read())
                break
            except urllib.error.HTTPError as exc:
                try:
                    data = json.loads(exc.read())  # Slumbot reports a bad move as an error body
                    break
                except ValueError:
                    if attempt == 5:
                        raise SlumbotError(f"{path}: {exc}") from exc
                    time.sleep(2 ** attempt)
            except (urllib.error.URLError, OSError, ValueError) as exc:
                if attempt == 5:
                    raise SlumbotError(f"{path}: {exc}") from exc
                time.sleep(2 ** attempt)
        if "error_msg" in data:
            raise SlumbotError(f"{path} {body}: {data['error_msg']}")
        self.token = data.get("token", self.token)
        if self.pause:
            time.sleep(self.pause)
        return data

    def new_hand(self) -> Dict[str, Any]:
        return self._post("new_hand", {"token": self.token} if self.token else {})

    def act(self, incr: str) -> Dict[str, Any]:
        return self._post("act", {"token": self.token, "incr": incr})


def parse_streets(action: str) -> List[List[str]]:
    """'b200c/kb300' -> [['b200', 'c'], ['k', 'b300']]."""
    streets = []
    for text in action.split("/"):
        moves, i = [], 0
        while i < len(text):
            if text[i] == "b":
                j = i + 1
                while j < len(text) and text[j].isdigit():
                    j += 1
                moves.append(text[i:j])
                i = j
            else:
                moves.append(text[i])
                i += 1
        streets.append(moves)
    return streets


class SlumbotHand:
    """One hand's link to Slumbot: what has been said and what is still unread."""

    def __init__(self, client: SlumbotClient):
        self.client = client
        self.reply = client.new_hand()
        self.client_pos = int(self.reply["client_pos"])  # 0 = big blind, 1 = small blind (button)
        self.consumed = 0  # moves of the action string the engine has applied
        self.sent: List[str] = []

    @property
    def over(self) -> bool:
        return "winnings" in self.reply

    def moves(self) -> List[tuple]:
        flat = []
        for street, moves in enumerate(parse_streets(self.reply.get("action", ""))):
            flat.extend((street, move) for move in moves)
        return flat

    def board(self) -> List[str]:
        return list(self.reply.get("board", []))

    def next_slumbot_move(self) -> str:
        moves = self.moves()
        if self.consumed >= len(moves):
            raise SlumbotError(f"engine asked Slumbot to act but no move is pending: {self.reply}")
        move = moves[self.consumed][1]
        self.consumed += 1
        return move

    def send(self, move: str) -> None:
        if self.over:
            raise SlumbotError(f"hand already over, cannot send {move}: {self.reply}")
        self.sent.append(move)
        self.reply = self.client.act(move)
        self.consumed += 1  # our own move is in the action string now


class SlumbotSeat:
    """The proxy seat: replays Slumbot's moves into the engine."""

    def __init__(self) -> None:
        self.name = SLUMBOT
        self.hand: Optional[SlumbotHand] = None

    def get_action(self, game_state: Dict[str, Any]):
        move = self.hand.next_slumbot_move()
        call = int(game_state.get("call_amount", 0) or 0)
        if move == "f":
            return "fold", 0
        if move in ("k", "c"):
            return "call", 0
        to = int(move[1:])  # Slumbot sizes are the player's total on this street
        top = int(game_state.get("current_bet", 0) or 0) + call
        return "raise", to - top


class BotSeat:
    """Our bot, reporting each of its decisions to Slumbot as it makes them."""

    def __init__(self, bot: Any) -> None:
        self.bot = bot
        self.name = bot.name
        self.hand: Optional[SlumbotHand] = None

    def get_action(self, game_state: Dict[str, Any]):
        action, amount = _unpack(self.bot.get_action(game_state))
        call = int(game_state.get("call_amount", 0) or 0)
        current = int(game_state.get("current_bet", 0) or 0)
        stack = int(game_state.get("stack_size", 0) or 0)
        min_raise = int(game_state.get("min_raise", 0) or 0)
        top = current + call
        if action == "fold" and call > 0:
            move = "f"
        elif action == "raise" and stack > call:
            amount = max(int(amount or 0), min_raise)
            to = min(top + amount, current + stack)
            move = f"b{to}"
            amount = to - top
        else:
            action, amount = "call", 0
            move = "c" if call > 0 else "k"
        self.hand.send(move)
        return action, amount

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.bot, attr)


def _unpack(decision: Any):
    if isinstance(decision, (tuple, list)):
        return str(decision[0]), decision[1] if len(decision) > 1 else 0
    action = getattr(decision, "action", None) or getattr(decision, "kind", None)
    return str(action), getattr(decision, "amount", 0)


class ScriptedDeck:
    """Deals the hole cards and board Slumbot reports, in the engine's draw order."""

    def __init__(self, hand: SlumbotHand, table: Any, bot_seat_index: int, hole: List[str]):
        self.hand = hand
        self.table = table
        self.bot_seat = bot_seat_index
        self.hole = [Card.new(c) for c in hole]
        self.dealt_holes = 0
        self.board_drawn = 0

    def _free(self, used: List[int], n: int) -> List[int]:
        pool = [Card.new(r + s) for r in "23456789TJQKA" for s in "shdc"]
        pool = [c for c in pool if c not in used]
        return random.sample(pool, n)

    def draw(self, n: int):
        if self.dealt_holes < 2:  # hole cards, one seat at a time in seat order
            seat = self.dealt_holes
            self.dealt_holes += 1
            if seat == self.bot_seat:
                return list(self.hole)
            return self._free(self.hole, 2)  # Slumbot's unknown cards: placeholders
        board = [Card.new(c) for c in self.hand.board()]
        if self.board_drawn + n > len(board):
            raise SlumbotError(f"engine needs board card {self.board_drawn + n} but Slumbot shows {board}")
        drawn = board[self.board_drawn:self.board_drawn + n]
        self.board_drawn += n
        # A placeholder card for Slumbot may now be on the board: swap it out.
        other = self.table.players[1 - self.bot_seat]
        if set(other.hole_cards or []) & set(board):
            other.hole_cards = self._free(self.hole + board, 2)
        return drawn if n > 1 else drawn


def play_match(bot_conf: str, hands: int, out: Path, pause: float = 0.0) -> None:
    config = json.loads((ENGINE_ROOT / "configs/cash/cash_ladder.json").read_text())
    library = _load_bot_library(config, engine_root=ENGINE_ROOT)
    cash = CashTableConfig.from_mapping({**(config.get("cash") or {}), "seats": 2, "stack_bb": STACK_BB,
                                         "small_blind": 50, "big_blind": 100, "rake_pct": 0.0})
    out.mkdir(parents=True, exist_ok=True)
    log = out / "hands.jsonl"
    done = sum(1 for _ in open(log)) if log.exists() else 0
    old = [json.loads(l) for l in open(log)] if done else []
    total = sum(h["winnings"] for h in old)
    edge = sum(h["winnings"] - (h.get("baseline_winnings") or 0) for h in old)
    client = SlumbotClient(pause=pause)
    with temporary_engine_config(_engine_overrides(config.get("engine") or {})):
        rows, specs = _expand_named_lineup(parse_lineup(f"{bot_conf}:1"), library)
        bots, population = _build_bots(rows, config.get("engine") or {}, specs)
        ours, theirs = BotSeat(bots[0]), SlumbotSeat()
        table = new_cash_table(cash)
        original_deck = table_module.Deck
        started = time.time()
        try:
            for number in range(done + 1, hands + 1):
                hand = SlumbotHand(client)
                ours.hand = theirs.hand = hand
                # play_cash_hand puts the button (heads-up: the small blind) on seat 0.
                seated = [ours, theirs] if hand.client_pos == 1 else [theirs, ours]
                bot_index = seated.index(ours)
                table_module.Deck = lambda seed, _h=hand, _i=bot_index: ScriptedDeck(_h, table, _i, _h.reply["hole_cards"])
                nets, events = play_cash_hand(table, seated, cash, 0)
                if not hand.over:
                    raise SlumbotError(f"engine finished hand {number} but Slumbot has not: {hand.reply}")
                won = int(hand.reply["winnings"])
                total += won
                edge += won - int(hand.reply.get("baseline_winnings") or 0)
                engine_net = nets[bot_index]
                record = {
                    "hand_no": number, "bot": bot_conf, "population": population[bots[0].name],
                    "position": "BTN" if hand.client_pos == 1 else "BB",
                    "hole_cards": hand.reply["hole_cards"], "slumbot_cards": hand.reply.get("bot_hole_cards"),
                    "board": hand.board(), "action": hand.reply.get("action"),
                    "winnings": won, "baseline_winnings": hand.reply.get("baseline_winnings"),
                    "engine_net": engine_net, "events": events,
                }
                with open(log, "a") as fh:
                    fh.write(json.dumps(record, default=str) + "\n")
                if number % 50 == 0 or number == hands:
                    rate = (number - done) / max(1e-9, time.time() - started)
                    print(f"hand {number}: total {total / 100:+.1f} bb = {total / number:+.1f} bb/100 "
                          f"; vs Slumbot's own play of the same cards {edge / number:+.1f} bb/100"
                          f" ({rate * 3600:.0f} hands/h)", flush=True)
        finally:
            table_module.Deck = original_deck


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bot", default="conf_cash_reg_v24")
    parser.add_argument("--hands", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pause", type=float, default=0.0, help="seconds between API calls")
    args = parser.parse_args(argv)
    play_match(args.bot, args.hands, args.out, args.pause)


if __name__ == "__main__":
    main()
