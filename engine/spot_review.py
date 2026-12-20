"""Review recognized spots from a recorded session against the GTOpen solution.

Reads the hero decisions ``recognition.tools.video_spots`` writes
(``*.decisions.jsonl``) and, for each preflop spot, rebuilds the action that
led to it from the bets and fold marks on the table, walks the loaded GTOpen
preflop solution along that line and reports the solver's mix and EVs for the
hero's hand.

For review after the session only: it reads a finished recording.

Postflop, a heads-up hand is rebuilt from the hero's chain of spots in it
(bets on the table and pot growth between streets) and solved from the flop in
GTOpen; the solver's mix for the hero's hand is read at each spot. Multiway
pots and lines that cannot be rebuilt are listed, not solved.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Mapping, Optional

from pathlib import Path

from engine import review_report
from engine.solver_check import (
    LAB_POSITIONS,
    POSTFLOP_ORDER,
    RARE_STEP,
    Server,
    class_index,
    class_name,
    fit_spot,
    flop_job,
    run_flops,
    walk_preflop,
)

EPS = 1e-6
LIVE = {"active", "in_hand", "unknown", "all_in"}


def preflop_steps(spot: Mapping[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """The preflop actions before the hero's turn, as ``walk_preflop`` steps.

    Each player's bet in front of them is taken as their total so far; a
    player marked folded with no more than the blind in front folded at their
    first turn. Returns ``None`` when the bets cannot come from one order of
    play (a re-raise the table no longer shows, a misread).
    """

    hero_pos = (spot.get("hero") or {}).get("position")
    if hero_pos not in LAB_POSITIONS:
        return None
    by_pos = {p.get("position"): p for p in spot.get("players") or [] if p.get("position")}
    contrib = {pos: 0.0 for pos in LAB_POSITIONS}
    contrib["SB"], contrib["BB"] = 0.5, 1.0
    target: Dict[str, float] = {}
    folded = set()
    for pos in LAB_POSITIONS:
        player = by_pos.get(pos)
        bet = None if player is None else player.get("current_bet_bb")
        target[pos] = max(contrib[pos], float(bet or 0.0))
        if pos == hero_pos:
            hero_bet = (spot.get("hero") or {}).get("current_bet_bb")
            target[pos] = max(contrib[pos], float(hero_bet or 0.0))
        elif player is None or player.get("status") not in LIVE:
            folded.add(pos)
    steps: List[Dict[str, Any]] = []
    out = set()
    acted = set()
    high = 1.0
    for turn in range(4 * len(LAB_POSITIONS)):
        pos = LAB_POSITIONS[turn % len(LAB_POSITIONS)]
        if pos in out:
            continue
        if pos in acted and contrib[pos] >= high - EPS:
            continue
        if pos == hero_pos and abs(contrib[pos] - target[pos]) < EPS:
            return steps
        goal = target[pos]
        if pos in folded and abs(goal - contrib[pos]) < EPS:
            steps.append({"p": pos, "a": "fold", "to": contrib[pos]})
            out.add(pos)
            continue
        if goal > high + EPS:
            steps.append({"p": pos, "a": "raise", "to": goal})
            high = goal
        elif goal >= high - EPS and contrib[pos] < high - EPS:
            steps.append({"p": pos, "a": "call", "to": high})
        elif contrib[pos] >= high - EPS:
            steps.append({"p": pos, "a": "check", "to": high})
        else:
            return None  # a live player behind the bet who already acted
        contrib[pos] = max(contrib[pos], goal)
        acted.add(pos)
        if pos in folded:
            # Put chips in, then folded to a later raise: they leave next turn.
            pass
    return None


LIMP_MODEL = "Data · CoinPoker · NL10 · Very loose-passive"


def limp_save_name(base: str, position: str) -> str:
    """The preflop game where `position` plays the limper model."""

    return f"{base}_limp_vs_{position}"


class Games:
    """Loads preflop games into the one server session on demand."""

    def __init__(self, server: Server, base: str):
        self.server = server
        self.base = base
        self.loaded: Optional[str] = None
        self.saves = set(server.call("GET", "/api/preflop/saves") or [])

    def use(self, name: str) -> bool:
        if name not in self.saves:
            return False
        if self.loaded != name:
            self.server.call("POST", "/api/preflop/load", {"name": name})
            self.server._cache.clear()
            self.loaded = name
        return True


def review_preflop(server: Server, spot: Mapping[str, Any], keep_limps: bool = False) -> Dict[str, Any]:
    hero = spot["hero"]
    cards = hero.get("hole_cards") or []
    if len(cards) != 2:
        return {"status": "skipped", "why": "hole cards not read"}
    steps = preflop_steps(spot)
    if steps is None:
        return {"status": "skipped", "why": "action line not rebuilt from the bets shown"}
    hand = {
        "seats": [{"name": pos, "position": pos} for pos in LAB_POSITIONS],
        "streets": {"preflop": steps},
        "cards": {hero["position"]: cards},
    }
    walk = walk_preflop(server, hand, scored=set())
    limpers = limps(steps)
    if walk["cut"] and limpers and not keep_limps:
        # The solution has no limps: answer as if the limpers had folded.
        hand["streets"]["preflop"] = [
            dict(s, a="fold", to=0.0) if s["p"] in limpers and s["a"] == "call" and s["to"] <= 1.0 else s
            for s in steps
        ]
        walk = walk_preflop(server, hand, scored=set())
    elif not keep_limps:
        limpers = []
    if walk["cut"]:
        return {"status": "skipped", "why": f"solution has no such line ({walk['cut']['why']})", "line": steps}
    path = walk["path"]
    node = server.node(path)
    if node.get("kind") != "action" or node.get("actor_pos") != hero["position"]:
        return {"status": "skipped", "why": "solution is not at the hero's turn", "line": steps}
    cls = class_index(cards)
    count = len(node["actions"])
    evs_all = server.action_evs(path)
    actions = []
    for index, action in enumerate(node["actions"]):
        actions.append({
            "label": action["label"],
            "kind": action["kind"],
            "to": action.get("to"),
            "freq": node["strategy"][index * 169 + cls],
            "range_freq": float(action["freq"]),
            "ev_bb": evs_all[index * 169 + cls] if evs_all else None,
        })
    best = max(actions, key=lambda a: a["freq"])
    played = [a for a in actions if a["freq"] >= 0.1]
    evs = [a["ev_bb"] for a in actions if a["ev_bb"] is not None and a["range_freq"] >= RARE_STEP]
    return {
        "status": "ok",
        "line": steps,
        "hand_class": class_name(cards),
        "actions": actions,
        "recommend": best["label"],
        "mixed": len(played) > 1,
        "ev_spread_bb": (max(evs) - min(evs)) if evs else None,
        "approx": (None if keep_limps else f"{len(limpers)} limper(s) taken as folded") if limpers else None,
        "model": f"{limpers[0]} limps as {LIMP_MODEL.split(' · ', 1)[1]}" if keep_limps and limpers else None,
    }


def review_limped(games: Games, rows: List[Dict[str, Any]]) -> int:
    """Answer the limped spots again in a game where the first limper plays
    the limper model, instead of treating the limpers as folded."""

    redone = 0
    by_limper: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        if row["street"] != "preflop" or not (row["review"].get("approx") or "").endswith("taken as folded"):
            continue
        steps = row["review"].get("line") or preflop_steps(row["spot_state"]) or []
        limpers = limps(steps)
        if limpers:
            by_limper.setdefault(limpers[0], []).append(row)
    for position, group in sorted(by_limper.items()):
        if not games.use(limp_save_name(games.base, position)):
            continue
        for row in group:
            review = review_preflop(games.server, row["spot_state"], keep_limps=True)
            if review.get("status") == "ok":
                review["base_answer"] = row["review"]["recommend"]
                row["review"] = review
                redone += 1
    return redone


def limps(steps: List[Mapping[str, Any]]) -> List[str]:
    """Players who called the big blind before anyone raised."""

    out = []
    for step in steps:
        if step["a"] == "raise":
            break
        if step["a"] == "call" and step["to"] <= 1.0:
            out.append(step["p"])
    return out


def describe_line(steps: List[Mapping[str, Any]]) -> str:
    shown = [f"{s['p']} {s['a']}{'' if s['a'] in ('fold', 'check', 'call') else ' ' + format(s['to'], 'g')}"
             for s in steps if s["a"] != "fold"]
    return ", ".join(shown) or "folded to hero"


def format_row(row: Mapping[str, Any]) -> str:
    spot = row["spot_state"]
    hero = spot["hero"]
    head = f"{int(row['t_start']) // 60:2d}:{int(row['t_start']) % 60:02d}  {hero['position']:<3} {''.join(hero.get('hole_cards') or ['??']):<5}"
    review = row["review"]
    if row["street"] != "preflop":
        board = "".join(spot.get("board") or [])
        where = f"{head} {row['street']:<5} {board:<11} pot {spot.get('pot_bb')} call {spot.get('call_amount_bb')}"
        if review["status"] != "ok":
            return f"{where}  {review.get('why', review['status'])}"
        mix = "  ".join(f"{a['label']} {a['freq']:.0%} ({a['ev_bb']:+.2f})" if a["ev_bb"] is not None else f"{a['label']} {a['freq']:.0%}"
                        for a in review["actions"] if a["freq"] >= 0.01)
        taken = review.get("taken")
        did = f"  you: {taken['a']}{'' if taken['a'] in ('check', 'call', 'fold') or taken.get('to') is None else ' ' + format(taken['to'], 'g')}" if taken else ""
        if review.get("loss_bb", 0) >= 0.05:
            did += f" (-{review['loss_bb']:.2f})"
        if review.get("size_note"):
            did += f" [{review['size_note']}]"
        note = f"  ~approx: {review['approx']}" if review.get("approx") else ""
        if review.get("unsettled"):
            did += "  ?solver unsettled here: its EVs and mix disagree"
        did += bot_note(review)
        return f"{where}  -> {review['recommend']}{' (mixed)' if review['mixed'] else ''}  |  {mix}{did}{note}"
    if review["status"] != "ok":
        return f"{head} pre   {review['why']}"
    mix = "  ".join(f"{a['label']} {a['freq']:.0%} ({a['ev_bb']:+.2f})" if a["ev_bb"] is not None else f"{a['label']} {a['freq']:.0%}"
                    for a in review["actions"] if a["freq"] >= 0.01)
    note = f"  ~approx: {review['approx']}" if review.get("approx") else ""
    if review.get("model"):
        note = f"  ~model: {review['model']}"
    if review.get("taken_label"):
        note = f"  you: {review['taken_label']}" + (f" (-{review['loss_bb']:.2f})" if review.get("loss_bb", 0) >= 0.05 else "") + note
        if review.get("size_note"):
            note += f" [{review['size_note']}]"
    elif review.get("taken"):
        note = f"  you: {review['taken']['a']}" + note
    if review.get("unsettled"):
        note += "  ?solver unsettled here: its EVs and mix disagree"
    note += bot_note(review)
    return f"{head} pre   [{describe_line(review['line'])}]  -> {review['recommend']}{' (mixed)' if review['mixed'] else ''}  |  {mix}{note}"


STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}



# ------------------------------------------------------------- postflop --

TOL = 0.2  # bb: amounts read off the table, rounded by the client
HAND_GAP_S = 240


def _street(spot: Mapping[str, Any]) -> str:
    return STREETS.get(spot.get("board_card_count") or 0, "?")


def group_hands(rows: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    """Rows of one hand: same hole cards, board growing, close in time.

    Two tables shown in turn interleave their rows; hole cards tell them apart.
    """

    hands: List[List[Dict[str, Any]]] = []
    open_by_cards: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        spot = row["spot_state"]
        key = "".join(sorted(spot["hero"].get("hole_cards") or []))
        board = spot.get("board") or []
        last = open_by_cards.get(key)
        if last and key:
            prev = last[-1]
            prev_board = prev["spot_state"].get("board") or []
            if (row["t_start"] - prev["t_start"] <= HAND_GAP_S and board[: len(prev_board)] == prev_board
                    and prev["spot_state"]["hero"].get("position") == spot["hero"].get("position")):
                last.append(row)
                continue
        chain = [row]
        hands.append(chain)
        if key:
            open_by_cards[key] = chain
    return hands


def _bets(spot: Mapping[str, Any], villain: str) -> tuple:
    hero_bet = float(spot["hero"].get("current_bet_bb") or 0.0)
    vil = next((p for p in spot.get("players") or [] if p.get("position") == villain), {})
    vil_bet = float(vil.get("current_bet_bb") or 0.0)
    return hero_bet, vil_bet


def _street_start(spot: Mapping[str, Any], villain: str) -> Optional[float]:
    if spot.get("pot_bb") is None:
        return None
    hero_bet, vil_bet = _bets(spot, villain)
    return float(spot["pot_bb"]) - hero_bet - vil_bet


def _finish_preflop(steps, spot, hero, villain, flop_pot) -> Optional[List[Dict[str, Any]]]:
    """The preflop steps up to the flop: the hero's action at its last preflop
    spot (found from the flop pot), then the villain's answer, the rest fold."""

    contrib = {pos: 0.0 for pos in LAB_POSITIONS}
    contrib["SB"], contrib["BB"] = 0.5, 1.0
    acted, out = set(), set()
    for step in steps:
        contrib[step["p"]] = max(contrib[step["p"]], step["to"])
        acted.add(step["p"])
        if step["a"] == "fold":
            out.add(step["p"])
    high = max(contrib.values())
    dead = sum(v for pos, v in contrib.items() if pos not in (hero, villain))
    each = (flop_pot - dead) / 2
    steps = list(steps)
    if abs(each - high) <= TOL:
        steps.append({"p": hero, "a": "check" if contrib[hero] >= high else "call", "to": high})
        each = high
    elif each > high + TOL:
        steps.append({"p": hero, "a": "raise", "to": round(each * 2) / 2})
        each = steps[-1]["to"]
    else:
        return None
    contrib[hero] = each
    acted.add(hero)
    start = LAB_POSITIONS.index(hero)
    for offset in range(1, len(LAB_POSITIONS)):
        pos = LAB_POSITIONS[(start + offset) % len(LAB_POSITIONS)]
        if pos in out or (pos in acted and contrib[pos] >= each - 1e-6):
            continue
        if pos == villain:
            steps.append({"p": pos, "a": "call" if contrib[pos] < each else "check", "to": each})
        else:
            steps.append({"p": pos, "a": "fold", "to": contrib[pos]})
    return steps


def _to_spot(state, target, hero_first) -> Optional[List[tuple]]:
    """Actions that take a street from ``state`` (hero bet, villain bet, who
    acts) to ``target`` (hero bet, villain bet) with the hero to act."""

    hb, vb, turn = state
    h, v = target
    out = []
    for _ in range(4):
        if turn == "hero" and abs(hb - h) <= TOL and abs(vb - v) <= TOL and (out or not hero_first or state[2] == "hero"):
            return out
        if turn == "hero":
            if h > hb + TOL:
                out.append(("hero", "bet" if vb <= TOL else "raise", h))
                hb = h
            elif abs(hb - vb) <= TOL:
                out.append(("hero", "check", hb))
            else:
                return None
            turn = "villain"
        else:
            if v > vb + TOL:
                out.append(("villain", "bet" if hb <= TOL else "raise", v))
                vb = v
            elif abs(hb - vb) <= TOL:
                out.append(("villain", "check", vb))
            else:
                return None
            turn = "hero"
    return None


def build_postflop_hand(chain: List[Dict[str, Any]]) -> Dict[str, Any]:
    pre_rows = [r for r in chain if _street(r["spot_state"]) == "preflop"]
    post_rows = [r for r in chain if _street(r["spot_state"]) not in ("preflop", "?")]
    first = post_rows[0]["spot_state"]
    hero = first["hero"]["position"]
    cards = first["hero"].get("hole_cards") or []
    if len(cards) != 2:
        return {"skip": "hole cards not read"}
    live = [p for p in first.get("players") or [] if p.get("position") not in (None, hero) and p.get("status") in LIVE]
    if len(live) != 1:
        return {"skip": f"{len(live) + 1} players at the flop (solver check is heads-up only)"}
    villain = live[0]["position"]
    if not pre_rows:
        return {"skip": "the hero's preflop spot was not seen"}
    pre_spot = pre_rows[-1]["spot_state"]
    steps = preflop_steps(pre_spot)
    if steps is None or limps(steps):
        return {"skip": "preflop line not rebuilt" if steps is None else "limped pot (no limps in the solution)"}
    flop_pot = _street_start(first, villain)
    steps = _finish_preflop(steps, pre_spot, hero, villain, flop_pot) if flop_pot else None
    if steps is None:
        return {"skip": "preflop pot does not fit one line"}
    hero_first = POSTFLOP_ORDER.index(hero) < POSTFLOP_ORDER.index(villain)
    names = {"hero": hero, "villain": villain}
    streets: Dict[str, List[Dict[str, Any]]] = {"preflop": steps, "flop": [], "turn": [], "river": []}
    taken: List[Optional[Dict[str, Any]]] = []  # the hero's action at each postflop decision
    slots: List[int] = []  # each postflop row's decision
    by_street: Dict[str, List[Dict[str, Any]]] = {}
    for row in post_rows:
        by_street.setdefault(_street(row["spot_state"]), []).append(row)
    order = [st for st in ("flop", "turn", "river") if st in by_street]
    if order != ["flop", "turn", "river"][: len(order)]:
        return {"skip": "a street of the hand was not seen"}
    for k, street in enumerate(order):
        rows = by_street[street]
        state = (0.0, 0.0, "hero" if hero_first else "villain")
        for row in rows:
            spot = row["spot_state"]
            target = _bets(spot, villain)
            moves = _to_spot(state, target, hero_first)
            if moves is None:
                return {"skip": f"{street} bets do not fit one line"}
            if not moves and row is not rows[0]:
                slots.append(len(taken) - 1)  # the same decision read twice
                continue
            slots.append(len(taken))
            if taken and taken[-1] is None and moves and moves[0][0] == "hero":
                taken[-1] = {"a": moves[0][1], "to": moves[0][2]}
            for who, act, to in moves:
                streets[street].append({"p": names[who], "a": act, "to": to, "allin": False})
            state = (target[0], target[1], "hero")
            taken.append(None)
        if k + 1 < len(order):
            nxt = _street_start(by_street[order[k + 1]][0]["spot_state"], villain)
            start = _street_start(rows[0]["spot_state"], villain)
            if nxt is None or start is None:
                return {"skip": "pot not read"}
            each = (nxt - start) / 2
            hb, vb, _ = state
            if abs(each - vb) <= TOL and vb > hb + TOL:
                tail = [("hero", "call", vb)]
            elif each <= TOL and abs(hb - vb) <= TOL:
                tail = [("hero", "check", 0.0)] + ([("villain", "check", 0.0)] if hero_first else [])
            elif each > vb + TOL:
                tail = [("hero", "bet" if vb <= TOL else "raise", each), ("villain", "call", each)]
            else:
                return {"skip": f"{street} pot growth does not fit one line"}
            taken[-1] = {"a": tail[0][1], "to": tail[0][2]}
            for who, act, to in tail:
                streets[street].append({"p": names[who], "a": act, "to": to, "allin": False})
    last = post_rows[-1]["spot_state"]
    placeholder = "check" if not last.get("call_amount_bb") else "call"
    to = _bets(last, villain)[1] if placeholder == "call" else _bets(last, villain)[0]
    streets[order[-1]].append({"p": hero, "a": placeholder, "to": to, "allin": False})
    seats = [{"name": pos, "position": pos} for pos in ("BTN", "SB", "BB", "UTG", "HJ", "CO")]

    def start_stack(pos):
        player = next((p for p in pre_spot.get("players") or [] if p.get("position") == pos), {})
        stack = player.get("stack_bb") if pos != hero else pre_spot["hero"].get("stack_bb")
        return (float(stack) + float(player.get("current_bet_bb") or 0.0)) if stack else 100.0

    return {
        "hand": {
            "seats": seats,
            "by_name": {seat["name"]: seat for seat in seats},
            "stack": {seat["name"]: start_stack(seat["name"]) for seat in seats},
            "cards": {hero: cards},
            "board": list(last.get("board") or []),
            "streets": streets,
            "id": f"t{int(chain[0]['t_start'])}",
            "table": "video",
        },
        "hero": hero,
        "rows": [r for r in post_rows if _street(r["spot_state"]) in order],
        "slots": slots,
        "taken": taken,
    }


def review_postflop(server: Server, hands: List[List[Dict[str, Any]]], gtopen: Path, name: str,
                    target: float, iterations: int) -> None:
    """Fill ``row["review"]`` for every postflop row of ``hands``."""

    jobs = []
    for chain in hands:
        post_rows = [r for r in chain if _street(r["spot_state"]) not in ("preflop", "?")]
        if not post_rows:
            continue
        built = build_postflop_hand(chain)
        if "skip" in built:
            for row in post_rows:
                row["review"] = {"status": "skipped", "why": built["skip"]}
            continue
        hand = built["hand"]
        pre = walk_preflop(server, hand, scored=set())
        why = None
        if pre["cut"]:
            why = f"solution has no such preflop line ({pre['cut']['why']})"
        elif not pre["end"] or not pre["end"].get("exportable"):
            why = "preflop solution does not reach this flop"
        job = None
        if not why:
            job = flop_job(hand, pre, server.export(pre["path"]), built["hero"])
            if "skip" in job:
                why = job["skip"]
            elif fit_spot(server, job) is None:
                why = "tree too big for the card"
        if why:
            for row in post_rows:
                row["review"] = {"status": "skipped", "why": why}
            continue
        job["_meta"]["built"] = built
        jobs.append(job)
    if not jobs:
        return
    print(f"solving {len(jobs)} heads-up flops in GTOpen ...", flush=True)
    results = run_flops(server, gtopen, name, jobs, target=target, iterations=iterations)
    for job in jobs:
        built = job["_meta"]["built"]
        result = results.get(job["id"]) or {}
        decisions = result.get("decisions") or []
        for row, index in zip(built["rows"], built["slots"]):
            if result.get("error") or index >= len(decisions):
                row["review"] = {"status": "skipped", "why": result.get("error") or "solve stopped before this spot"}
                continue
            decision = decisions[index]
            actions = [{"label": a["label"], "kind": a["kind"], "to": a.get("amount"),
                        "freq": decision["mine"][i], "ev_bb": decision["evs"][i] if decision.get("evs") else None}
                       for i, a in enumerate(decision["actions"])]
            best = max(actions, key=lambda a: a["freq"])
            row["review"] = {
                "status": "ok",
                "actions": actions,
                "recommend": best["label"],
                "mixed": sum(1 for a in actions if a["freq"] >= 0.1) > 1,
                "taken": built["taken"][index],
                "approx": "hand outside the solved range" if job["_meta"].get("added") else None,
                "fitted": job["_meta"].get("fitted") or None,
            }


# ------------------------------------------------------- hero's actions --

FOLLOW_S = 40  # look this long after a decision for what the hero did


NEXT_HAND_S = 300  # how far ahead to look for the table's next hand


HERO_KEYS: set = set()  # the hero's own name key, found in every frame


def _name_keys(spot: Mapping[str, Any]) -> set:
    """Opponents' names reduced to their first letters: OCR noise mostly
    hits the middle and the case of a name."""

    keys = set()
    for player in spot.get("players") or []:
        name = "".join(ch for ch in (player.get("name") or "").lower() if ch.isalnum())
        if len(name) >= 4:
            keys.add(name[:3])
    return keys - HERO_KEYS


def find_hero_keys(frames: List[Dict[str, Any]]) -> None:
    from collections import Counter

    HERO_KEYS.clear()
    counts = Counter(key for frame in frames for key in _name_keys(frame["spot_state"]))
    if counts:
        key, seen = counts.most_common(1)[0]
        if seen >= 0.8 * len(frames):
            HERO_KEYS.add(key)


def _same_table(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    return len(_name_keys(a) & _name_keys(b)) >= 2


def _from_next_hand(frames: List[Dict[str, Any]], row: Mapping[str, Any], cards: List[str]) -> Optional[Dict[str, Any]]:
    """A fold read from the hero's stack in the table's next hand.

    When the window switched tables and the hand was never seen again, an
    unchanged stack at the next hand means the hero put nothing more in:
    a fold when facing a bet. More money tells nothing certain (a raise
    that won, or a call that won), so only the fold is read.
    """

    spot = row["spot_state"]
    call = float(spot.get("call_amount_bb") or 0.0)
    stack0 = spot["hero"].get("stack_bb")
    if call <= 0 or stack0 is None:
        return None
    for frame in frames:
        if frame["t"] <= row["t_end"] or frame["t"] > row["t_end"] + NEXT_HAND_S:
            continue
        state = frame["spot_state"]
        mine = sorted(state["hero"].get("hole_cards") or [])
        if len(mine) != 2 or mine == cards or not _same_table(spot, state):
            continue
        stack = state["hero"].get("stack_bb")
        if stack is None:
            continue
        posted = state["hero"].get("current_bet_bb")
        if posted is None:  # blind chip not read: the position tells
            posted = {"SB": 0.5, "BB": 1.0}.get(state["hero"].get("position"), 0.0)
        stack = float(stack) + float(posted)
        if abs(stack - float(stack0)) <= 0.25:
            return {"a": "fold", "to": float(spot["hero"].get("current_bet_bb") or 0.0), "from": "next hand"}
        if stack > float(stack0) + 0.25 and not spot.get("board"):
            # preflop money won without a flop: the hero raised and took it
            return {"a": "raise", "to": None, "from": "next hand"}
        return None
    return None


def read_taken(frames: List[Dict[str, Any]], row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """What the hero did at a decision, from the frames after it.

    A frame of the same table (same hole cards, or the same opponents'
    stacks when the hero's cards are gone) with the hero's cards gone is a
    fold; a bigger bet in front of the hero is a call or raise to it; a new
    board card or a new pot with nothing in front is a check or call.
    """

    spot = row["spot_state"]
    cards = sorted(spot["hero"].get("hole_cards") or [])
    if len(cards) != 2:
        return None
    board = spot.get("board") or []
    bet0 = float(spot["hero"].get("current_bet_bb") or 0.0)
    call = float(spot.get("call_amount_bb") or 0.0)
    pot0 = spot.get("pot_bb")
    stack0 = spot["hero"].get("stack_bb")
    for frame in frames:
        if frame["t"] <= row["t_end"] or frame["t"] > row["t_end"] + FOLLOW_S:
            continue
        state = frame["spot_state"]
        hero = state["hero"]
        mine = sorted(hero.get("hole_cards") or [])
        if mine and mine != cards:
            if _same_table(spot, state):
                break  # this table's next hand: the hand ended unseen
            continue  # the other table
        if not mine and not _same_table(spot, state):
            continue
        if not mine:
            if hero.get("status") in ("folded", "empty") and not state.get("board"):
                return {"a": "fold", "to": bet0}
            if hero.get("status") in ("folded", "empty"):
                return {"a": "fold", "to": bet0} if (state.get("board") or []) == board else None
            continue
        if state.get("hero_decision") and (state.get("board") or []) == board and state.get("pot_bb") == pot0:
            continue  # still deciding
        bet = float(hero.get("current_bet_bb") or 0.0)
        stack = hero.get("stack_bb")
        if not hero.get("current_bet_bb") and stack is not None and stack0 is not None and float(stack) < float(stack0) - 0.25:
            bet = bet0 + float(stack0) - float(stack)  # bet chip not read: the stack tells
        new_board = state.get("board") or []
        if len(new_board) > len(board):
            return {"a": "call" if call > 0 else "check", "to": bet0 + call}
        if bet > bet0 + call + 0.25:
            return {"a": "raise" if (call > 0 or not board) else "bet", "to": bet}
        if call > 0 and bet >= bet0 + call - 0.25:
            return {"a": "call", "to": bet0 + call}
    return _from_next_hand(frames, row, cards)


def _tree_index(actions: List[Mapping[str, Any]], taken: Mapping[str, Any]) -> Optional[int]:
    kinds = [a["kind"] for a in actions]
    if taken["a"] in ("fold", "check", "call"):
        if taken["a"] in kinds:
            return kinds.index(taken["a"])
        if taken["a"] == "check" and "call" in kinds:
            return kinds.index("call")
        return None
    sized = [i for i, a in enumerate(actions) if a["kind"] in ("bet", "raise", "jam", "allin") and a.get("to") is not None]
    if not sized:
        return None
    if taken.get("to") is None:  # size unseen: the solver's most played size
        return max(sized, key=lambda i: actions[i].get("freq") or 0.0)
    return min(sized, key=lambda i: abs(float(actions[i]["to"]) - taken["to"]))


def grade(review: Dict[str, Any]) -> None:
    """Add the solver's view of the hero's action: its share and EV loss."""

    taken = review.get("taken")
    if review.get("status") != "ok" or not taken:
        return
    index = _tree_index(review["actions"], taken)
    if index is None:
        return
    chosen = review["actions"][index]
    review["taken_label"] = chosen["label"]
    review["taken_freq"] = chosen["freq"]
    if taken["a"] in ("bet", "raise") and taken.get("to") and chosen.get("to") and abs(taken["to"] - chosen["to"]) > 0.25 * chosen["to"]:
        review["size_note"] = f"size {taken['to']:g} where the solver's is {chosen['to']:g}"
    priced = [a for a in review["actions"] if a["ev_bb"] is not None and (a["freq"] >= 0.01 or a is chosen)]
    if chosen["ev_bb"] is None or not priced:
        return
    top = max(priced, key=lambda a: a["freq"])
    best = max(a["ev_bb"] for a in priced)
    if best - top["ev_bb"] > 0.02:
        # the strategy and its own EVs disagree here: the solve is not
        # settled at this node, so no loss is claimed
        review["unsettled"] = True
        return
    review["loss_bb"] = max(0.0, best - chosen["ev_bb"])


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("decisions", help="*.decisions.jsonl from recognition.tools.video_spots")
    parser.add_argument("--server", default="http://127.0.0.1:3737")
    parser.add_argument("--gtopen", default=str(Path.home() / "poker-ai" / "GTOpen"))
    parser.add_argument("--preflop-save", default="bot_sizes_6max_100bb")
    parser.add_argument("--name", default="spot_review", help="GTOpen hands session for the postflop solves")
    parser.add_argument("--no-postflop", action="store_true", help="answer preflop spots only")
    parser.add_argument("--target", type=float, default=0.5, help="flop accuracy, %% of the pot")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--out", help="write the reviews as JSONL here")
    parser.add_argument("--html", help="write a report page here")
    parser.add_argument("--videos", help="folder with the recording, to embed it in the report page")
    parser.add_argument("--bot", help="also show this engine bot's decision at each spot, e.g. conf_cash_reg_v30")
    parser.add_argument("--bot-only", action="store_true",
                        help="no solver: only the --bot decisions, in seconds (no GTOpen server needed)")
    parser.add_argument("--stats-format", choices=["cash", "mtt"],
                        help="persist public observations and supply statistics to --bot")
    parser.add_argument("--stats-db", default="~/.local/share/poker-ai/review.sqlite3")
    args = parser.parse_args(argv)
    if args.stats_format:
        if not args.bot or not args.decisions.endswith(".decisions.jsonl"):
            parser.error("--stats-format requires --bot and *.decisions.jsonl")
        refuse_unfinished(Path(args.decisions.replace(".decisions.jsonl", ".jsonl")))
    refuse_unfinished(Path(args.decisions))
    if args.bot_only:
        if not args.bot:
            raise SystemExit("--bot-only needs --bot")
        return bot_only(args)

    server = Server(args.server)
    games = Games(server, args.preflop_save)
    if not games.use(args.preflop_save):
        raise SystemExit(f"no preflop save named {args.preflop_save}")

    rows = []
    with open(args.decisions, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row["street"] = _street(row["spot_state"])
            row["review"] = (review_preflop(server, row["spot_state"]) if row["street"] == "preflop"
                             else {"status": "pending", "why": "postflop not solved (--no-postflop)"})
            rows.append(row)
    redone = review_limped(games, rows)
    if redone:
        print(f"{redone} limped spot(s) answered in games with the limper modelled")
    games.use(args.preflop_save)
    if not args.no_postflop:
        review_postflop(server, group_hands(rows), Path(args.gtopen), args.name, args.target, args.iterations)
    frames_path = Path(args.decisions.replace(".decisions.jsonl", ".jsonl"))
    frames = []
    if frames_path.exists() and frames_path != Path(args.decisions):
        with open(frames_path, encoding="utf-8") as handle:
            frames = [json.loads(line) for line in handle]
        find_hero_keys(frames)
    for row in rows:
        review = row["review"]
        if review.get("status") == "ok" and not review.get("taken") and frames:
            review["taken"] = read_taken(frames, row)
        grade(review)
    if args.bot:
        bot_review(rows, args.bot, args)
    for row in rows:
        print(format_row(row))
    pre = [r for r in rows if r["street"] == "preflop"]
    post = [r for r in rows if r["street"] != "preflop"]
    ok_pre = [r for r in pre if r["review"]["status"] == "ok"]
    ok_post = [r for r in post if r["review"]["status"] == "ok"]
    approx = [r for r in ok_pre if r["review"].get("approx")]
    print(f"\n{len(rows)} hero decisions: {len(pre)} preflop ({len(ok_pre)} answered, {len(approx)} approximate), "
          f"{len(post)} postflop ({len(ok_post)} solved)")
    unsettled = [r for r in rows if r["review"].get("unsettled")]
    if unsettled:
        print(f"{len(unsettled)} spot(s) where the solver's mix and EVs disagree: frequencies shown, no loss claimed")
    graded = [r for r in rows if "loss_bb" in r["review"]]
    if graded:
        lost = sum(r["review"]["loss_bb"] for r in graded)
        off = [r for r in graded if r["review"]["taken_freq"] < 0.05]
        print(f"your action read at {len(graded)} solved spots: {len(off)} the solver plays under 5%, "
              f"{lost:.2f} bb given up in total vs the solver's best")
        for r in sorted(graded, key=lambda r: -r["review"]["loss_bb"])[:8]:
            rv = r["review"]
            if rv["loss_bb"] < 0.05:
                break
            hero = r["spot_state"]["hero"]
            print(f"  {rv['loss_bb']:5.2f} bb  {int(r['t_start']) // 60:2d}:{int(r['t_start']) % 60:02d} "
                  f"{hero['position']} {''.join(hero['hole_cards'])} {r['street']}: you {rv['taken_label']} "
                  f"({rv['taken_freq']:.0%} in the solver), solver {rv['recommend']}")
    for index, hand in enumerate(group_hands(rows)):
        for row in hand:
            row["hand"] = index
    report = [report_row(row) for row in rows]
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in report:
                handle.write(json.dumps(row) + "\n")
    if args.html:
        video = None
        if frames and args.videos:
            video = Path(args.videos) / frames[0]["video"]
        review_report.write(args.html, report, f"Session review · {Path(args.decisions).name.split('.')[0]}", video)
        print(f"report page: {args.html}")


# ------------------------------------------------------------------ bot --

FINISHED_AFTER_S = 120


def refuse_unfinished(path: Path) -> None:
    """Review reads a finished recording: a decisions file still being
    written (changed in the last two minutes) is refused."""

    import time

    if not path.exists():
        raise SystemExit(f"no file {path}")
    age = time.time() - path.stat().st_mtime
    if age < FINISHED_AFTER_S:
        raise SystemExit(f"{path.name} changed {age:.0f} s ago: review runs on a finished session only; "
                         f"try again in {FINISHED_AFTER_S - age:.0f} s")


def bot_only(args: argparse.Namespace) -> None:
    rows = []
    with open(args.decisions, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            row["street"] = _street(row["spot_state"])
            row["review"] = {"status": "skipped", "why": "no solver (--bot-only)"}
            rows.append(row)
    bot_review(rows, args.bot, args)
    frames_path = Path(args.decisions.replace(".decisions.jsonl", ".jsonl"))
    frames = []
    if frames_path.exists() and frames_path != Path(args.decisions):
        with open(frames_path, encoding="utf-8") as handle:
            frames = [json.loads(line) for line in handle]
        find_hero_keys(frames)
    answered = 0
    for row in rows:
        spot = row["spot_state"]
        hero = spot["hero"]
        taken = read_taken(frames, row) if frames else None
        if taken:
            row["review"]["taken"] = taken
        bot = row["review"]["bot"]
        answered += "action" in bot
        board = "".join(spot.get("board") or [])
        you = "" if not taken else f"  you: {taken['a']}" + (
            f" {taken['to']:g}" if taken["a"] in ("bet", "raise") and taken.get("to") else "")
        print(f"{int(row['t_start']) // 60:2d}:{int(row['t_start']) % 60:02d}  {hero['position']:<3} "
              f"{''.join(hero.get('hole_cards') or ['??']):<5} {row['street']:<7} {board:<11} "
              f"pot {spot.get('pot_bb')} call {spot.get('call_amount_bb')}{you}{bot_note(row['review'])}")
    print(f"\n{len(rows)} hero decisions, {answered} answered by {args.bot}")
    for index, hand in enumerate(group_hands(rows)):
        for row in hand:
            row["hand"] = index
    report = [report_row(row) for row in rows]
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in report:
                handle.write(json.dumps(row) + "\n")
    if args.html:
        video = Path(args.videos) / frames[0]["video"] if frames and args.videos else None
        review_report.write(args.html, report, f"Bot review · {Path(args.decisions).name.split('.')[0]}", video)
        print(f"report page: {args.html}")


def bot_config_path(name: str) -> Path:
    path = Path(name)
    if path.suffix == ".json" and path.exists():
        return path
    path = Path(__file__).resolve().parents[1] / "bot_configs" / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"no bot config {path}")
    return path


def bot_review(rows: List[Dict[str, Any]], name: str, args=None) -> None:
    """Ask an engine bot for its decision at each recorded spot, through the
    recognizer's bot bridge, and grade it against the solver like the hero's
    action: ``review["bot"]``."""

    import sys

    repo = Path(__file__).resolve().parents[2]
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    try:
        from recognition.recognizer import bot_bridge
    except ImportError as exc:
        raise SystemExit(f"--bot needs the recognition package next to the engine (poker-ai repo): {exc}")

    config = bot_config_path(name)
    if args and args.stats_format:
        from recognition.recognizer.review_stats import enrich
        path = Path(args.decisions.replace(".decisions.jsonl", ".jsonl"))
        with path.open(encoding="utf-8") as stream:
            enrich(rows, [json.loads(line) for line in stream], args.stats_format, args.stats_db)
    for row in rows:
        spot = row["spot_state"]
        review = row["review"]
        try:
            decision = bot_bridge.decide_with_engine_bot(spot, config_path=config, review=True)
        except bot_bridge.IncompleteSpot as exc:
            review["bot"] = {"why": str(exc)}
            continue
        except Exception as exc:  # a misread spot the engine cannot take
            review["bot"] = {"why": f"bot error: {exc}"}
            continue
        label = decision["action_label"]
        call = float(spot.get("call_amount_bb") or 0.0)
        kind = {"Check": "check", "Call": "call", "Fold": "fold"}.get(label, "bet" if call <= 0 else "raise")
        taken = {"a": kind, "to": decision["raise_to_bb"]}
        text = label if decision["raise_to_bb"] is None else f"{label} {decision['raise_to_bb']:g}"
        out = {"name": decision["bot"], "action": text, "equity": bot_bridge.decision_equity(decision)}
        if review.get("status") == "ok":
            graded = {"status": "ok", "actions": review["actions"], "taken": taken}
            grade(graded)
            for key in ("taken_label", "taken_freq", "loss_bb", "unsettled"):
                if key in graded:
                    out[key] = graded[key]
        review["bot"] = out


def bot_note(review: Mapping[str, Any]) -> str:
    bot = review.get("bot")
    if not bot:
        return ""
    if "action" not in bot:
        return f"  bot: - ({bot.get('why')})"
    note = f"  bot: {bot['action']}"
    if bot.get("loss_bb", 0) >= 0.05:
        note += f" (-{bot['loss_bb']:.2f})"
    return note


def report_row(row: Mapping[str, Any]) -> Dict[str, Any]:
    spot = row["spot_state"]
    return {"t": row["t_start"], "hand": row.get("hand", 0), "street": row["street"], "hero": spot["hero"],
            "board": spot.get("board"), "pot_bb": spot.get("pot_bb"), "call_bb": spot.get("call_amount_bb"),
            "review": row["review"]}


if __name__ == "__main__":
    main()
