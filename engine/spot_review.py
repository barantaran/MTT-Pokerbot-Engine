"""Review recognized spots from a recorded session against the GTOpen solution.

Reads the hero decisions ``recognition.tools.video_spots`` writes
(``*.decisions.jsonl``) and, for each preflop spot, rebuilds the action that
led to it from the bets and fold marks on the table, walks the loaded GTOpen
preflop solution along that line and reports the solver's mix and EVs for the
hero's hand.

For review after the session only: it reads a finished recording.

Postflop spots are listed but not solved yet.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Mapping, Optional

from engine.solver_check import (
    LAB_POSITIONS,
    RARE_STEP,
    Server,
    class_index,
    class_name,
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


def review_preflop(server: Server, spot: Mapping[str, Any]) -> Dict[str, Any]:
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
    if walk["cut"] and limpers:
        # The solution has no limps: answer as if the limpers had folded.
        hand["streets"]["preflop"] = [
            dict(s, a="fold", to=0.0) if s["p"] in limpers and s["a"] == "call" and s["to"] <= 1.0 else s
            for s in steps
        ]
        walk = walk_preflop(server, hand, scored=set())
    else:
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
        "approx": f"{len(limpers)} limper(s) taken as folded" if limpers else None,
    }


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
        return f"{head} {row['street']:<5} {board:<11} pot {spot.get('pot_bb')}  call {spot.get('call_amount_bb')}  -> postflop: not solved yet"
    if review["status"] != "ok":
        return f"{head} pre   {review['why']}"
    mix = "  ".join(f"{a['label']} {a['freq']:.0%} ({a['ev_bb']:+.2f})" if a["ev_bb"] is not None else f"{a['label']} {a['freq']:.0%}"
                    for a in review["actions"] if a["freq"] >= 0.01)
    note = f"  ~approx: {review['approx']}" if review.get("approx") else ""
    return f"{head} pre   [{describe_line(review['line'])}]  -> {review['recommend']}{' (mixed)' if review['mixed'] else ''}  |  {mix}{note}"


STREETS = {0: "preflop", 3: "flop", 4: "turn", 5: "river"}


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("decisions", help="*.decisions.jsonl from recognition.tools.video_spots")
    parser.add_argument("--server", default="http://127.0.0.1:3737")
    parser.add_argument("--preflop-save", default="bot_sizes_6max_100bb")
    parser.add_argument("--out", help="write the reviews as JSONL here")
    args = parser.parse_args(argv)

    server = Server(args.server)
    try:
        server.call("POST", "/api/preflop/node", {"path": []})
    except RuntimeError as error:
        if "no preflop game" not in str(error):
            raise
        server.call("POST", "/api/preflop/load", {"name": args.preflop_save})

    rows = []
    with open(args.decisions, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            spot = row["spot_state"]
            row["street"] = STREETS.get(spot.get("board_card_count") or 0, "?")
            row["review"] = review_preflop(server, spot) if row["street"] == "preflop" else {"status": "pending"}
            rows.append(row)
            print(format_row(row))
    pre = [r for r in rows if r["street"] == "preflop"]
    ok = [r for r in pre if r["review"]["status"] == "ok"]
    approx = [r for r in ok if r["review"].get("approx")]
    print(f"\n{len(rows)} hero decisions: {len(pre)} preflop ({len(ok)} answered by the solution, {len(approx)} of them approximate), "
          f"{len(rows) - len(pre)} postflop (not solved yet)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps({"t": row["t_start"], "street": row["street"],
                                         "hero": row["spot_state"]["hero"], "review": row["review"]}) + "\n")


if __name__ == "__main__":
    main()
