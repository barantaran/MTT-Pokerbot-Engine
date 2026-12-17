"""How far a bot's decisions are from solver play, scored by a local GTOpen.

Reads hands logged by ``engine.cash_session --log-hands DIR`` and scores every
decision of one population against GTOpen (https://github.com/MatthewPDingle/GTOpen):

- before the flop, each hand is walked down a solved Preflop Lab game (load it
  in the server first, see ``--preflop-save``); a decision's loss is the best
  solved action's EV for the bot's hand class less the EV of what it did;
- a hand that reaches the flop heads-up becomes a job for GTOpen's hand
  checker (``/api/hands/run``), the same job its "My Hands" page builds: the
  two ranges the preflop solve brings to the flop, the hand's real pot and
  stacks, and the bet sizes really used put on the menus. GTOpen solves the
  flop, walks the hand down it and prices each of the bot's decisions.

A loss is in big blinds. Only solved play is read: after an opponent's action
the solve takes under 5% of the time postflop (0.1% preflop) the walk stops,
since no range is known behind it. Multiway flops are not scored.

The solver measures distance from equilibrium, not strength against a field:
some distance is deliberate exploitation.

    python -m engine.solver_check --hands runs/hand_logs/x --population cash_reg_v2 --name x
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import random
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

RANKS = "23456789TJQKA"
LAB_POSITIONS = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
POSTFLOP_ORDER = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]
RARE_STEP = 1e-3  # preflop: a line the solve takes less often is not solved
PLAYED = 0.05  # postflop: GTOpen's own line (solver::reasons::PLAYED)
NOISE_BB = 0.05  # GTOpen: a smaller loss is solve noise, not a mistake
ADDED_WEIGHT = 0.05  # bot hand outside the solved range: added at this weight
DEFAULT_ALLIN = 67  # percent of the effective stack
MAX_RAISES = 3  # bets + raises a street allows; GTOpen's default of 10 makes flop trees too big for the card
DEFAULT_MENU = {
    "oop": {"bet": ["33", "75", "75"], "raise": ["60", "60", "60"], "donk": ["", "", ""]},
    "ip": {"bet": ["33 75", "75", "75"], "raise": ["60", "60", "60"], "donk": ["", "", ""]},
}


def class_index(cards: Sequence[str]) -> int:
    """The 169-class index GTOpen uses (row = high rank, suited above the diagonal)."""

    (r1, s1), (r2, s2) = [(RANKS.index(c[0]), c[1]) for c in cards]
    hi, lo = max(r1, r2), min(r1, r2)
    if hi == lo:
        return hi * 14
    return hi * 13 + lo if s1 == s2 else lo * 13 + hi


def class_name(cards: Sequence[str]) -> str:
    a, b = sorted(cards, key=lambda c: -RANKS.index(c[0]))
    if a[0] == b[0]:
        return a[0] + b[0]
    return a[0] + b[0] + ("s" if a[1] == b[1] else "o")


class Server:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self._cache: Dict[Tuple[str, str], Any] = {}

    def call(self, method: str, path: str, body: Any = None, cache: bool = False) -> Any:
        key = (path, json.dumps(body, sort_keys=True))
        if cache and key in self._cache:
            return self._cache[key]
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.url + path, data=data, method=method, headers={"content-type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                out = json.loads(response.read() or b"null")
        except urllib.error.HTTPError as error:  # the server says why in the body
            raise RuntimeError(f"{method} {path}: {error.code} {error.read().decode()[:300]}") from None
        if cache:
            self._cache[key] = out
        return out

    def node(self, path: List[int]) -> Dict[str, Any]:
        return self.call("POST", "/api/preflop/node", {"path": path}, cache=True)

    def action_evs(self, path: List[int]) -> Optional[List[float]]:
        return (self.call("POST", "/api/preflop/action-evs", {"path": path}, cache=True) or {}).get("evs")

    def export(self, path: List[int]) -> Dict[str, Any]:
        return self.call("POST", "/api/preflop/export", {"path": path}, cache=True)


# ------------------------------------------------------------ hand logs --


def parse_hand(row: Mapping[str, Any]) -> Dict[str, Any]:
    """A logged hand as seats, cards, and per-street actions in big blinds.

    An action's ``to`` is the player's total on that street after it; ``kind``
    is fold / check / call / bet / raise; ``allin`` when it used the last chip.
    """

    bb = float(row["big_blind"])
    seats = [dict(seat) for seat in row["seats"]]
    by_name = {seat["name"]: seat for seat in seats}
    stack0 = {seat["name"]: None for seat in seats}
    for event in row["events"]:
        if event.get("type") == "hand_start":
            for player in event.get("players", []):
                if player.get("name") in stack0:
                    stack0[player["name"]] = player.get("stack")
    cards: Dict[str, List[str]] = {}
    board: List[str] = []
    streets: Dict[str, List[Dict[str, Any]]] = {"preflop": [], "flop": [], "turn": [], "river": []}
    put = collections.defaultdict(float)  # this street, chips
    spent = collections.defaultdict(float)  # this hand, chips
    street = "preflop"
    for event in row["events"]:
        kind = event.get("type")
        if kind == "post_blind":
            put[event["player"]] += event["amount"]
            spent[event["player"]] += event["amount"]
        elif kind == "deal":
            cards[event["player"]] = list(event["cards"])
        elif kind == "board":
            board.extend(event["cards"])
            street = event.get("street") or {3: "flop", 4: "turn", 5: "river"}[len(board)]
            put = collections.defaultdict(float)
        elif kind == "action":
            name = event["player"]
            amount = float(event.get("amount", 0) or 0)
            facing = float(event.get("call_amount", 0) or 0)
            action = event["action"]
            if action == "call" and facing == 0:
                action = "check"
            elif action == "raise" and facing == 0 and street != "preflop":
                action = "bet"
            put[name] += amount
            spent[name] += amount
            start = stack0.get(name)
            streets[event.get("street", street)].append({
                "p": name,
                "a": action,
                "to": put[name] / bb,
                "allin": start is not None and amount > 0 and spent[name] >= float(start),
            })
    return {
        "bb": bb,
        "seats": seats,
        "by_name": by_name,
        "stack": {name: (float(value) / bb if value is not None else 100.0) for name, value in stack0.items()},
        "cards": cards,
        "board": board,
        "streets": streets,
        "nets": row.get("nets"),
        "id": f"{row['deal_seed']}-{row['rotation']}",
    }


def iter_hands(paths: Sequence[str]):
    for pattern in paths:
        files = sorted(glob.glob(str(Path(pattern) / "**" / "*.jsonl"), recursive=True)) or sorted(glob.glob(pattern))
        for path in files:
            table = Path(path).parent.name
            with open(path) as handle:
                for line in handle:
                    hand = parse_hand(json.loads(line))
                    hand["table"] = table
                    hand["id"] = f"{table}-{hand['id']}"
                    yield hand


# -------------------------------------------------------------- preflop --


def _pick_preflop(actions: Sequence[Mapping[str, Any]], step: Mapping[str, Any]) -> int:
    kinds = [a["kind"] for a in actions]
    if step["a"] in ("fold", "check", "call"):
        return kinds.index(step["a"]) if step["a"] in kinds else -1
    raises = [i for i, a in enumerate(actions) if a["kind"] in ("raise", "jam")]
    if not raises:
        return -1
    if step.get("allin"):
        jams = [i for i in raises if actions[i]["kind"] == "jam"]
        if jams:
            return jams[0]
    return min(raises, key=lambda i: abs(float(actions[i]["to"]) - step["to"]))


def preflop_spot(raises_before: int, raised_already: bool) -> str:
    """RFI, vs open, vs 3-bet (after opening), cold vs 3-bet (not in yet), ..."""

    name = {0: "RFI", 1: "vs open", 2: "vs 3-bet", 3: "vs 4-bet"}.get(raises_before, "vs 5-bet+")
    return name if raised_already or raises_before < 2 else "cold " + name


def walk_preflop(server: Server, hand: Mapping[str, Any], scored: set) -> Dict[str, Any]:
    out: Dict[str, Any] = {"decisions": [], "cut": None, "path": None, "end": None}
    lab_seat = {seat["name"]: LAB_POSITIONS.index(seat["position"]) for seat in hand["seats"]}
    path: List[int] = []
    raises = 0
    raised: set = set()
    for step in hand["streets"]["preflop"]:
        view = server.node(path)
        if view.get("kind") != "action":
            out["cut"] = {"who": "game", "why": "tree ended before the hand"}
            return out
        if view["actor"] != lab_seat[step["p"]]:
            out["cut"] = {"who": "game", "why": f"order: tree has {view.get('actor_pos')}"}
            return out
        if view.get("strategy_note") or view.get("branch_probability", 1) < 1e-6:
            out["cut"] = {"who": "line", "why": "line not solved"}
            return out
        index = _pick_preflop(view["actions"], step)
        if index < 0:
            out["cut"] = {"who": "tree", "why": f"no {step['a']} in the tree"}
            return out
        freq = float(view["actions"][index]["freq"])
        hero = step["p"] in scored
        if hero:
            cls = class_index(hand["cards"][step["p"]])
            evs_all = server.action_evs(path)
            n = len(view["actions"])
            evs = [evs_all[a * 169 + cls] for a in range(n)] if evs_all else None
            freqs = [float(a["freq"]) for a in view["actions"]]
            mine = [view["strategy"][a * 169 + cls] for a in range(n)] if view.get("strategy") else None
            loss = None
            if evs:
                best = max(v for a, v in enumerate(evs) if a == index or freqs[a] >= RARE_STEP)
                loss = max(0.0, best - evs[index])
            out["decisions"].append({
                "street": "pre",
                "player": step["p"],
                "pos": view["actor_pos"],
                "spot": preflop_spot(raises, step["p"] in raised),
                "cls": class_name(hand["cards"][step["p"]]),
                "actions": [a["label"] for a in view["actions"]],
                "freqs": freqs,
                "mine": mine,
                "chosen": index,
                "evs": evs,
                "loss": loss,
                "rough": freq < RARE_STEP,
            })
        if step["a"] == "raise":
            raises += 1
            raised.add(step["p"])
        if freq < RARE_STEP:
            out["cut"] = {"who": "hero" if hero else "other", "why": f"{view['actions'][index]['label']} at {freq:.4f}"}
            return out
        path.append(index)
    out["path"] = path
    out["end"] = server.node(path)
    return out


# ----------------------------------------------------------------- flop --


def _with_size(sizes: str, pct: float) -> str:
    parts = [s for s in str(sizes or "").replace(",", " ").split() if s]
    want = str(max(1, round(pct)))
    numeric = [(float(s), i) for i, s in enumerate(parts) if not s.lower().endswith("x")]
    if not numeric:
        return " ".join(parts + [want])
    _, best = min(numeric, key=lambda item: abs(item[0] - pct))
    parts[best] = want
    return " ".join(dict.fromkeys(parts))


def flop_job(hand: Mapping[str, Any], pre: Mapping[str, Any], export: Mapping[str, Any], hero: str) -> Dict[str, Any]:
    """GTOpen's ``flopJob`` (web/js/hand_check.js) for one of our hands."""

    end = pre["end"]
    live = [seat["name"] for seat in hand["seats"] if end["live"][LAB_POSITIONS.index(seat["position"])]]
    if len(live) != 2 or hero not in live:
        return {"skip": f"{len(live)} players at the flop" if len(live) != 2 else "bot not in the flop"}
    if len(hand["board"]) < 3:
        return {"skip": "no flop"}
    pos = {name: hand["by_name"][name]["position"] for name in live}
    first, last = sorted(live, key=lambda name: POSTFLOP_ORDER.index(pos[name]))
    seat = [first, last]
    who = {first: 0, last: 1}
    pre_put = collections.defaultdict(float)
    for step in hand["streets"]["preflop"]:
        pre_put[step["p"]] = step["to"]
    blinds = {hand["seats"][1]["name"]: 0.5, hand["seats"][2]["name"]: 1.0}
    paid = {seat_["name"]: max(pre_put.get(seat_["name"], 0.0), blinds.get(seat_["name"], 0.0)) for seat_ in hand["seats"]}
    cap = sorted(paid.values())[-2]
    pot = sum(min(value, cap) for value in paid.values())
    behind = {name: hand["stack"][name] - min(paid[name], cap) for name in live}
    stack = min(behind.values())
    if stack <= 0.01:
        return {"skip": "all-in preflop"}
    hero_w = who[hero]
    sizes = [
        [{"bet": DEFAULT_MENU[side]["bet"][st], "raise": DEFAULT_MENU[side]["raise"][st],
          "donk": DEFAULT_MENU[side]["donk"][st] if side == "oop" else ""} for st in range(3)]
        for side in ("oop", "ip")
    ]
    steps: List[Dict[str, Any]] = []
    flop_pot = pot
    aggressor = None
    allin = DEFAULT_ALLIN
    last_mine = -1
    spent = [0.0, 0.0]
    used = [[set(), set(), set()], [set(), set(), set()]]  # bet sizes the hand used
    raises_needed = 0
    for st, street in enumerate(("flop", "turn", "river")):
        if len(hand["board"]) < 3 + st:
            break
        if st > 0:
            steps.append({"kind": "card", "card": hand["board"][2 + st]})
        put = [0.0, 0.0]
        raises: List[List[float]] = [[], []]
        street_agg = None
        for action in hand["streets"][street]:
            w = who.get(action["p"])
            if w is None:
                continue
            step = {"kind": "action", "who": w, "action": action["a"]}
            if action["a"] in ("bet", "raise"):
                step["to"] = round(action["to"], 4)
                facing = put[1 - w]
                if facing > 0:
                    raises[w].append(action["to"] / facing)
                else:
                    pct = action["to"] / pot * 100
                    key = "donk" if (w == 0 and st > 0 and aggressor == 1) else "bet"
                    sizes[w][st][key] = _with_size(sizes[w][st][key], pct)
                    used[w][st].add(str(max(1, round(pct))))
                if not action["allin"] and (spent[w] + action["to"]) / stack >= DEFAULT_ALLIN / 100:
                    allin = 100
                street_agg = w
            if action["a"] in ("bet", "raise", "call"):
                put[w] = action["to"]
            if w == hero_w:
                last_mine = len(steps)
            steps.append(step)
        for w in (0, 1):
            if raises[w]:
                sizes[w][st]["raise"] = " ".join(dict.fromkeys(f"{max(1.01, m):.2f}x" for m in raises[w]))
        raises_needed = max(raises_needed, len(raises[0]) + len(raises[1]))
        if st > 0 and not (raises[0] or raises[1]):
            # an 8 GB card holds a 100bb flop tree whole only without turn and
            # river raises; a street keeps them when the hand raised there
            sizes[0][st]["raise"] = sizes[1][st]["raise"] = ""
        pot += put[0] + put[1]
        spent = [spent[0] + put[0], spent[1] + put[1]]
        aggressor = street_agg
    if last_mine < 0:
        return {"skip": "nothing to decide postflop"}
    combo = "".join(hand["cards"][hero])
    ranges = [export["range_oop"], export["range_ip"]]
    held = float((end.get("reaches_all") or [[]] * 6)[LAB_POSITIONS.index(pos[hero])][class_index(hand["cards"][hero])] or 0)
    added = held < ADDED_WEIGHT
    if added:
        ranges[hero_w] = f"{ranges[hero_w]},{combo}:{ADDED_WEIGHT}"
    return {
        "id": f"{hand['id']}-{hero}",
        "hero": hero_w,
        "combo": combo,
        "steps": steps[: last_mine + 1],
        "spot": {
            "board": "".join(hand["board"][:3]),
            "range_oop": ranges[0],
            "range_ip": ranges[1],
            "starting_pot": round(flop_pot, 4),
            "effective_stack": round(stack, 4),
            "rake_pct": 0,
            "rake_cap": 0,
            "allin_threshold": allin,
            "add_allin": False,
            "max_raises": MAX_RAISES,
            "oop": sizes[0],
            "ip": sizes[1],
            "positions": [pos[first], pos[last]],
        },
        "_meta": {
            "added": added,
            "pot_type": export.get("pot_type"),
            "hero_pos": pos[hero],
            "hero_ip": hero_w == 1,
            "hero_pfr": _last_raiser(hand) == hero,
            "used": [[sorted(u) for u in side] for side in used],
            "raises_needed": raises_needed,
            "table": hand["table"],
        },
    }


def _trim_range(text: str, weight: float, keep_class: str) -> str:
    out = []
    for part in text.split(","):
        name, _, w = part.partition(":")
        if w and float(w) < weight and name != keep_class:
            continue
        out.append(part)
    return ",".join(out)


def fit_spot(server: Server, job: Dict[str, Any], margin: float = 0.95) -> Optional[str]:
    """Strip the job's tree until GTOpen can hold it whole on the card.

    A tree that does not fit is still solved, a part at a time, but a decision
    the solve plays under 5% is re-solved with the action forced, and that
    runs only on the CPU (minutes, not seconds). Least harmful first: combos
    under 2% weight, menu sizes the hand did not use, a third raise. Returns
    the steps taken, or None when the tree cannot be made to fit.
    """

    spot = job["spot"]
    meta = job["_meta"]

    def fits() -> bool:
        try:
            info = server.call("POST", "/api/spot", spot)
        except RuntimeError as error:
            # GTOpen refuses a tree over its memory cap outright (400 "tree too large").
            if "tree too large" in str(error):
                return False
            raise
        meta["vram_mb"] = info.get("vram_mb")
        cap = info.get("gpu_cap_mb") or 0
        return not info.get("gpu_available") or info["vram_mb"] <= cap * margin

    def trim():
        hero_class = class_name([job["combo"][:2], job["combo"][2:]])
        spot["range_oop"] = _trim_range(spot["range_oop"], 0.02, hero_class if job["hero"] == 0 else "")
        spot["range_ip"] = _trim_range(spot["range_ip"], 0.02, hero_class if job["hero"] == 1 else "")

    def lean_menu():
        for w, side in enumerate(("oop", "ip")):
            for st in range(3):
                used = meta["used"][w][st]
                menu = spot[side][st]["bet"].split()
                spot[side][st]["bet"] = " ".join(used) if used else (menu[0] if menu else "")

    def fewer_raises():
        if meta["raises_needed"] > 2:
            raise LookupError
        spot["max_raises"] = 2

    def one_raise():
        if meta["raises_needed"] > 1:
            raise LookupError
        spot["max_raises"] = 1

    def trim_more():
        hero_class = class_name([job["combo"][:2], job["combo"][2:]])
        spot["range_oop"] = _trim_range(spot["range_oop"], 0.1, hero_class if job["hero"] == 0 else "")
        spot["range_ip"] = _trim_range(spot["range_ip"], 0.1, hero_class if job["hero"] == 1 else "")

    taken = []
    if fits():
        return ""
    for label, step in (("trimmed ranges", trim), ("lean menu", lean_menu), ("max 2 raises", fewer_raises),
                        ("max 1 raise", one_raise), ("ranges over 10%", trim_more)):
        try:
            step()
        except LookupError:
            continue
        taken.append(label)
        if fits():
            return ", ".join(taken)
    return None


def _last_raiser(hand: Mapping[str, Any]) -> Optional[str]:
    raiser = None
    for step in hand["streets"]["preflop"]:
        if step["a"] == "raise":
            raiser = step["p"]
    return raiser


def run_flops(server: Server, gtopen: Path, name: str, jobs: List[Dict[str, Any]], *, target: float,
              iterations: int, poll: float = 5.0) -> Dict[str, Any]:
    payload = [{k: v for k, v in job.items() if not k.startswith("_")} for job in jobs]
    server.call("POST", "/api/hands/run", {
        "name": name, "jobs": payload, "max_iterations": iterations, "target": target, "order": "quickest",
    })
    started = time.time()
    last = -1
    while True:
        status = server.call("GET", "/api/hands/status")
        if status.get("done") != last:
            last = status.get("done")
            print(f"  flops {status.get('done')}/{status.get('total')}  {time.time() - started:.0f} s", flush=True)
        if not status.get("running"):
            if status.get("error"):
                print("  hands check error:", status["error"])
            break
        time.sleep(poll)
    results_path = gtopen / "saves" / "hands" / f"{name}.flops.json"
    data = json.loads(results_path.read_text()) if results_path.exists() else {}
    return data.get("results", data)


# --------------------------------------------------------------- report --


def postflop_node(decision: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    kinds = [a.get("kind") for a in decision.get("actions", [])]
    street = {0: "flop", 1: "turn", 2: "river"}.get(decision.get("street"), "?")
    if "call" in kinds:
        node = "facing bet"
    else:
        node = "c-bet spot" if meta.get("hero_pfr") else "can bet"
    return f"{street} {node}"


def summarize(decisions: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [d for d in decisions if isinstance(d.get("loss"), (int, float))]
    if not scored:
        return {"n": 0}
    losses = [d["loss"] for d in scored]
    in_mix = [d for d in scored if d.get("mine") and (d["mine"][d["chosen"]] or 0) >= PLAYED]
    mistakes = [d for d in scored if d["loss"] >= NOISE_BB and d not in in_mix]
    return {
        "n": len(scored),
        "mean_loss_bb": sum(losses) / len(losses),
        "in_solver_mix": len(in_mix) / len(scored),
        "mistake_rate": len(mistakes) / len(scored),
        "total_loss_bb": sum(losses),
    }


def deal_of(hand_id: str) -> str:
    """The deal a scored copy comes from: its id less the seat rotation and the
    player ("table-seed-rotation-player" -> "table-seed")."""

    return hand_id.rsplit("-", 2)[0]


def deal_spread(decisions: Sequence[Mapping[str, Any]], deals: Sequence[str], total_hands: float,
                seed: int = 0, rounds: int = 1000) -> Tuple[float, float, float]:
    """A spot's bb/100 90% range when the solved deals are drawn again (a
    bootstrap over deals: one lucky or unlucky deal moves a spot a lot), and
    the share of its loss from its single costliest deal."""

    per_deal: Dict[str, float] = collections.defaultdict(float)
    for d in decisions:
        if isinstance(d.get("loss"), (int, float)):
            per_deal[d.get("deal") or deal_of(d["hand"])] += d["loss"]
    total = sum(per_deal.values())
    if not deals or total <= 0:
        return 0.0, 0.0, 0.0
    values = [per_deal.get(deal, 0.0) for deal in deals]
    rng = random.Random(seed)
    sums = sorted(sum(rng.choice(values) for _ in values) for _ in range(rounds))
    scale = 100 / max(1, total_hands)
    return sums[int(0.05 * rounds)] * scale, sums[int(0.95 * rounds) - 1] * scale, max(per_deal.values()) / total


def format_table(title: str, groups: Mapping[str, List[Dict[str, Any]]], total_hands: float,
                 deals: Sequence[str] = (), seed: int = 0) -> str:
    head = f"{'spot':<26}{'decisions':>10}{'in mix':>9}{'mistakes':>10}{'loss bb/dec':>13}{'bb/100':>9}"
    if deals:
        head += f"{'90% range':>13}{'top deal':>10}"
    lines = [title, head]
    for key in sorted(groups, key=lambda k: -summarize(groups[k]).get("total_loss_bb", 0)):
        s = summarize(groups[key])
        if not s["n"]:
            continue
        line = (
            f"{key:<26}{s['n']:>10}{s['in_solver_mix']:>9.0%}{s['mistake_rate']:>10.0%}"
            f"{s['mean_loss_bb']:>13.3f}{100 * s['total_loss_bb'] / max(1, total_hands):>9.1f}"
        )
        if deals:
            low, high, top = deal_spread(groups[key], deals, total_hands, seed)
            line += f"{f'{low:.1f}-{high:.1f}':>13}{top:>10.0%}"
        lines.append(line)
    return "\n".join(lines)


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--hands", nargs="+", required=True, help="hand-log directories or JSONL files")
    parser.add_argument("--population", required=True, help="population whose decisions are scored")
    parser.add_argument("--name", required=True, help="name of the GTOpen hands session and report")
    parser.add_argument("--server", default="http://127.0.0.1:3737")
    parser.add_argument("--gtopen", default=str(Path.home() / "poker-ai" / "GTOpen"))
    parser.add_argument("--preflop-save", default="bot_sizes_6max_100bb",
                        help="GTOpen Preflop Lab save to load when the server has no preflop game built")
    parser.add_argument("--max-hands", type=int, default=0, help="score at most this many hands")
    parser.add_argument("--max-flops", type=int, default=0, help="solve at most this many flops (0 = none)")
    parser.add_argument("--target", type=float, default=0.5, help="flop accuracy, %% of the pot")
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--out", help="write the full result as JSON here")
    parser.add_argument("--sample", choices=("random", "first"), default="random",
                        help="which distinct flops --max-flops solves: a seeded random draw over all "
                             "deals, or the first ones in file order (the old way: the earliest deals only)")
    parser.add_argument("--seed", type=int, default=0, help="seed of --sample random and of the bootstrap")
    parser.add_argument("--reuse", action="store_true",
                        help="read flop results GTOpen already saved under --name instead of solving again")
    args = parser.parse_args(argv)

    server = Server(args.server)
    if args.preflop_save:
        try:
            server.call("POST", "/api/preflop/node", {"path": []})
        except RuntimeError as error:
            if "no preflop game" not in str(error):
                raise
            server.call("POST", "/api/preflop/load", {"name": args.preflop_save})

    pre_decisions: List[Dict[str, Any]] = []
    cuts = collections.Counter()
    jobs: List[Dict[str, Any]] = []
    skips = collections.Counter()
    fit_notes = collections.Counter()
    seen_jobs: Dict[str, Dict[str, Any]] = {}
    hu_flops = 0  # heads-up flops the bot decided on, copies included
    hands = 0
    hero_hands = 0
    for hand in iter_hands(args.hands):
        if args.max_hands and hands >= args.max_hands:
            break
        hands += 1
        scored = {seat["name"] for seat in hand["seats"] if seat["population"] == args.population}
        if not scored:
            continue
        hero_hands += len(scored)
        pre = walk_preflop(server, hand, scored)
        for decision in pre["decisions"]:
            decision["table"] = hand["table"]
            decision["hand"] = hand["id"]
        pre_decisions.extend(pre["decisions"])
        if pre["cut"]:
            cuts[f"preflop {pre['cut']['who']}"] += 1
            continue
        if not pre["end"] or not pre["end"].get("exportable"):
            if pre["end"] and sum(pre["end"].get("live") or []) > 2:
                skips["multiway flop"] += 1
            continue
        export = server.export(pre["path"])
        for hero in sorted(scored):
            job = flop_job(hand, pre, export, hero)
            if "skip" in job:
                skips[job["skip"]] += 1
                continue
            hu_flops += 1
            key = json.dumps([job["spot"], job["steps"], job["combo"], job["hero"]], sort_keys=True)
            if key in seen_jobs:
                seen_jobs[key]["_meta"]["copies"].append(job["id"])
                continue
            seen_jobs[key] = job
            job["_meta"]["copies"] = [job["id"]]
    order = list(seen_jobs.values())
    if args.sample == "random":
        # spread the solved flops over every deal: the first ones in file order
        # are the same few hundred deals in every check
        random.Random(args.seed).shuffle(order)
    for job in order:
        if not args.max_flops or len(jobs) >= args.max_flops:
            job["_meta"]["skip"] = "over --max-flops"
            continue
        fitted = fit_spot(server, job)
        if fitted is None:
            job["_meta"]["skip"] = "tree too big for the card"
            continue
        job["_meta"]["fitted"] = fitted
        if fitted:
            fit_notes[fitted] += 1
        jobs.append(job)
    for job in seen_jobs.values():
        if job["_meta"].get("skip"):
            skips[job["_meta"]["skip"]] += len(job["_meta"]["copies"])

    print(f"{hands} hands, {hero_hands} {args.population} seat-hands, "
          f"{len(pre_decisions)} preflop decisions, {hu_flops} heads-up flops with a bot decision, "
          f"{len(seen_jobs)} distinct, {len(jobs)} to solve")
    if cuts:
        print("preflop walks stopped:", dict(cuts))
    if skips:
        print("flops not scored:", dict(skips))
    if fit_notes:
        print("trees cut to fit the card:", dict(fit_notes))

    post_decisions: List[Dict[str, Any]] = []
    flop_cuts = collections.Counter()
    solved_flops = 0
    if args.max_flops and jobs:
        chosen = jobs[: args.max_flops]
        saved = Path(args.gtopen) / "saves" / "hands" / f"{args.name}.flops.json"
        if args.reuse and saved.exists():
            data = json.loads(saved.read_text())
            results = data.get("results", data)
        else:
            results = run_flops(server, Path(args.gtopen), args.name, chosen,
                                target=args.target, iterations=args.iterations)
        by_id = {job["id"]: job for job in chosen}
        for job_id, result in results.items():
            job = by_id.get(job_id)
            if job is None or not isinstance(result, Mapping):
                continue
            if result.get("error"):
                flop_cuts["error"] += 1
                continue
            copies = job["_meta"]["copies"]
            solved_flops += len(copies)
            cut = result.get("cut")
            if cut:
                flop_cuts[f"stopped after {cut.get('who')}"] += len(copies)
            for decision in result.get("decisions") or []:
                for copy_id in copies:  # a deal replayed in another seat order counts again, as preflop
                    decision = dict(decision)
                    decision["table"] = job["_meta"]["table"]
                    decision["node"] = postflop_node(decision, job["_meta"])
                    decision["hand"] = copy_id
                    decision["deal"] = deal_of(copy_id)
                    decision["combo"] = job["combo"]
                    decision["added"] = job["_meta"]["added"]
                    decision["fitted"] = job["_meta"].get("fitted")
                    post_decisions.append(decision)

    print()
    print(format_table("PREFLOP (vs solved 6-max 100bb game with the bot's sizes)",
                       _group(pre_decisions, lambda d: f"{d['pos']} {d['spot']}"), hero_hands))
    tables = {d["table"] for d in pre_decisions}
    if len(tables) > 1:
        print()
        print(format_table("PREFLOP by table", _group(pre_decisions, lambda d: d["table"]),
                           hero_hands))
        print("  (bb/100 per table is over all tables' seat-hands; compare the loss per decision)")
    if post_decisions:
        print()
        # bb/100 over all the bot's hands, as if every heads-up flop were like the solved ones
        scale = hero_hands * solved_flops / max(1, hu_flops)
        deals = sorted({deal_of(copy_id) for job in chosen if job["id"] in results
                        for copy_id in job["_meta"]["copies"]})
        print(format_table(f"POSTFLOP ({solved_flops} of {hu_flops} heads-up flops solved over {len(deals)} deals; "
                           "bb/100 extrapolated)",
                           _group(post_decisions, lambda d: d["node"]), scale,
                           deals=deals, seed=args.seed))
        print("  90% range: bootstrap over deals; top deal: share of the spot's loss from its costliest deal")
        if flop_cuts:
            print("flop walks:", dict(flop_cuts))
    print()
    for label, decisions, per in (("preflop", pre_decisions, hero_hands),
                                  ("postflop", post_decisions, hero_hands * solved_flops / max(1, hu_flops))):
        s = summarize(decisions)
        if s["n"]:
            print(f"{label:<9} {s['n']:>6} decisions  in solver mix {s['in_solver_mix']:.0%}  "
                  f"mistakes {s['mistake_rate']:.0%}  mean loss {s['mean_loss_bb']:.3f} bb  "
                  f"= {100 * s['total_loss_bb'] / max(1, per):.1f} bb/100")
            if label == "postflop":
                low, high, _ = deal_spread(decisions, deals, per, args.seed)
                print(f"{'':<9} 90% range over deals {low:.1f}-{high:.1f} bb/100")
    worst = sorted((d for d in pre_decisions + post_decisions if isinstance(d.get("loss"), (int, float))),
                   key=lambda d: -d["loss"])[:15]
    if worst:
        print("\ncostliest decisions")
        for d in worst:
            what = d["actions"][d["chosen"]] if d["street"] == "pre" else d["actions"][d["chosen"]].get("label")
            hand_txt = d.get("cls") or d.get("combo")
            board = d.get("board") or ""
            board = "".join(board) if isinstance(board, list) else str(board)
            print(f"  {d['loss']:6.2f} bb  {d.get('node') or d['pos'] + ' ' + d['spot']:<22} {hand_txt:<6} {board:<12} "
                  f"played {what}  ({d['table']} {d['hand']})")
    if args.out:
        Path(args.out).write_text(json.dumps({
            "population": args.population, "hands": hands, "seat_hands": hero_hands,
            "preflop": pre_decisions, "postflop": post_decisions,
            "preflop_cuts": dict(cuts), "flop_skips": dict(skips), "flop_cuts": dict(flop_cuts),
        }, default=str))


def _group(decisions, key):
    groups: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for d in decisions:
        groups[key(d)].append(d)
    return groups


if __name__ == "__main__":
    main()
