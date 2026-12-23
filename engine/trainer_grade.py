"""Solver grades for hands played at the trainer table (``engine.human_table``).

A grade runs ``engine.solver_check`` on one hand, for the hero only, in a
child process, against the local GTOpen server: preflop decisions from the
solved preflop game, and the flop, turn and river when the hand went to a
heads-up flop. Jobs run one at a time (GTOpen solves one hands job at a time).

Files, in the session folder:

- ``grades/<no>/hands_000.jsonl`` - the hand handed to solver_check;
- ``grades/<no>.raw.json`` - solver_check's full output;
- ``grades/<no>.json`` - the grade the page shows (see ``grade_rows``).

A hand graded once is read from its file after that, also after a restart.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from engine.solver_check import NOISE_BB, PLAYED

OFF_LINE = 0.01  # hand weight left at the node below which the solver's mix is not trained

ENGINE_ROOT = Path(__file__).resolve().parents[1]
STREETS = {"pre": "preflop", 0: "flop", 1: "turn", 2: "river"}
NOTES = {  # solver_check's reasons for leaving a street out, in the page's words
    "multiway flop": "the flop was multiway (only heads-up flops are solved)",
    "stopped after other": "the opponent made a play the solver almost never makes, so later streets have no solved range",
    "stopped after hero": "you made a play the solver almost never makes, so the rest of the hand has no solved range",
    "error": "the solver failed on this flop",
    "preflop other": "an opponent made a preflop play the solver almost never makes",
    "preflop hero": "you made a preflop play the solver almost never makes, so later decisions have no solved range",
}


def _label(decision: Mapping[str, Any], index: int) -> str:
    action = decision["actions"][index]
    return action if isinstance(action, str) else str(action.get("label", ""))


def _mix(decision: Mapping[str, Any]) -> str:
    """The solver's play with this hand: its actions at 5% or more."""
    mine = decision.get("mine") or []
    parts = sorted(((f or 0.0, i) for i, f in enumerate(mine)), reverse=True)
    return " / ".join(f"{_label(decision, i)} {f:.0%}" for f, i in parts if f >= 0.05)


def _deal_seed(decision: Mapping[str, Any]) -> Optional[int]:
    """The deck seed in a decision's hand id ("<table>-<seed>-<rotation>[-<player>]")."""
    match = re.search(r"-(\d+)-\d+(?:-|$)", str(decision.get("hand", "")))
    return int(match.group(1)) if match else None


def grade_rows(raw: Mapping[str, Any], deal_seed: Optional[int] = None) -> Dict[str, Any]:
    """The page's grade from solver_check output: one row per decision, in
    the order played, and why any street was left out. With deal_seed, only
    that hand's decisions (a batch check holds many hands); the skip reasons
    of a batch are not per hand, so they are left out then."""
    rows: List[Dict[str, Any]] = []
    for decision in list(raw.get("preflop") or []) + list(raw.get("postflop") or []):
        if deal_seed is not None and _deal_seed(decision) != deal_seed:
            continue
        loss = decision.get("loss")
        if not isinstance(loss, (int, float)):
            continue
        chosen = int(decision["chosen"])
        evs = decision.get("evs") or []
        best = max(range(len(evs)), key=lambda i: evs[i]) if evs else chosen
        mine = decision.get("mine") or []
        # a hand the solver had (almost) all folded earlier has no trained mix
        # here (an even split is the untouched start), but its EVs still hold
        off_line = isinstance(decision.get("held"), (int, float)) and decision["held"] < OFF_LINE
        in_mix = not off_line and bool(mine) and (mine[chosen] or 0.0) >= PLAYED
        verdict = "ok" if in_mix or loss < NOISE_BB else ("small" if loss < 1.0 else "mistake")
        street = decision.get("street")
        board = decision.get("board") or []
        rows.append({
            "street": STREETS.get(street, str(street)),
            "spot": (decision.get("node") or "").split(" ", 1)[-1] if decision.get("node")
            else f"{decision.get('pos', '')} {decision.get('spot', '')}".strip(),
            "hand": decision.get("combo") or decision.get("cls") or "",
            "board": "".join(board) if isinstance(board, list) else str(board),
            "pot_bb": round(float(decision["pot"]), 2) if isinstance(decision.get("pot"), (int, float)) else None,
            "played": _label(decision, chosen),
            "best": _label(decision, best),
            "solver": "off the solver's line (it folds this hand earlier)" if off_line else _mix(decision),
            "loss_bb": round(float(loss), 2),
            "verdict": verdict,
        })
    notes = []
    if deal_seed is None:
        for key in ("preflop_cuts", "flop_skips", "flop_cuts"):
            for reason in (raw.get(key) or {}):
                notes.append(NOTES.get(str(reason), str(reason)))
    return {
        "decisions": rows,
        "total_loss_bb": round(sum(r["loss_bb"] for r in rows), 2),
        "notes": notes,
    }


def _saw_flop(record: Mapping[str, Any]) -> bool:
    folded = {e.get("player") for e in record.get("events") or [] if e.get("type") == "action"
              and e.get("action") == "fold" and e.get("street") == "preflop"}
    boards = any(e.get("type") == "board" for e in record.get("events") or [])
    return boards and "Hero" not in folded


class Grader:
    """Queues grade requests and runs them one job at a time on a worker
    thread. A job is one hand (the page's button) or a batch of hands
    ("grade all"), checked in one solver_check run and split by hand."""

    def __init__(self, out_dir: Path, *, server: str = "http://127.0.0.1:3737",
                 gtopen: Optional[Path] = None, timeout: float = 1800.0):
        self.dir = Path(out_dir) / "grades"
        self.settings = Path(out_dir) / "grading.json"  # kept across restarts
        try:
            self.auto = bool(json.loads(self.settings.read_text()).get("auto"))
        except (OSError, ValueError):
            self.auto = False  # grade each hand when it ends
        self.server = server.rstrip("/")
        self.gtopen = gtopen
        self.timeout = timeout
        self.lock = threading.Lock()
        self.state: Dict[int, Dict[str, Any]] = {}
        self.chunk = 50  # hands per solver run
        self.seq = 0  # request order, for "hands ahead" in the queue
        self._losses: Dict[int, float] = {}
        self.jobs: "queue.Queue[List[Mapping[str, Any]]]" = queue.Queue()
        self.thread = threading.Thread(target=self._work, name="trainer-grade", daemon=True)
        self.thread.start()

    def losses(self) -> Dict[int, float]:
        """Solver loss (bb) of each graded hand; files are read once."""
        for no in self.graded():
            if no not in self._losses:
                try:
                    self._losses[no] = float(json.loads((self.dir / f"{no}.json").read_text()).get("total_loss_bb", 0.0))
                except (OSError, ValueError):
                    continue
        return dict(self._losses)

    def graded(self) -> List[int]:
        return sorted(int(p.stem) for p in self.dir.glob("*.json") if p.stem.isdigit()) if self.dir.exists() else []

    def mistake_hands(self, min_loss_bb: float = 1.0, limit: int = 50) -> List[int]:
        """Graded hands with a decision that cost min_loss_bb or more, costliest
        first."""
        found: Dict[int, float] = {}
        for no in self.graded():
            grade = json.loads((self.dir / f"{no}.json").read_text())
            worst = max((d["loss_bb"] for d in grade.get("decisions", []) if d.get("verdict") == "mistake"), default=0.0)
            if worst >= min_loss_bb:
                found[no] = worst
        return sorted(found, key=lambda no: -found[no])[:limit]

    def server_up(self) -> bool:
        try:
            with urllib.request.urlopen(self.server + "/", timeout=3):
                return True
        except Exception:
            return False

    def status(self, hand_no: int) -> Dict[str, Any]:
        path = self.dir / f"{hand_no}.json"
        if path.exists():
            return {"status": "done", **json.loads(path.read_text())}
        with self.lock:
            state = dict(self.state.get(hand_no) or {"status": "none"})
            if state["status"] == "queued":
                state["ahead"] = len({s["seq"] for s in self.state.values() if s["status"] in ("queued", "running")
                                      and s["seq"] < state["seq"]})
        if state["status"] == "running":
            state["seconds"] = round(time.time() - state["at"])
        return state

    def set_auto(self, on: bool) -> None:
        self.auto = bool(on)
        self.settings.parent.mkdir(parents=True, exist_ok=True)
        self.settings.write_text(json.dumps({"auto": self.auto}))

    def on_finish(self, record: Mapping[str, Any]) -> None:
        """A finished hand is graded when auto grading is on, and always when
        it was a replay drill (the point of replaying it is the new grade)."""
        if self.auto or str(record.get("drill", "")).startswith("replay"):
            self.request(record)

    def summary(self) -> Dict[str, Any]:
        """Grading at a glance, for the page: hands graded, waiting, running."""
        with self.lock:
            states = list(self.state.values())
        running = [s for s in states if s["status"] == "running"]
        return {
            "auto": self.auto,
            "graded": len(self.graded()),
            "queued": sum(1 for s in states if s["status"] == "queued"),
            "running": len(running),
            "seconds": round(time.time() - min(s["at"] for s in running)) if running else 0,
        }

    def request(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        result = self.request_many([record])
        return result if result.get("status") == "error" else self.status(int(record["hand_no"]))

    def request_many(self, records: List[Mapping[str, Any]]) -> Dict[str, Any]:
        """Queue the hands not graded, queued or running yet, as one job."""
        todo = [r for r in records if self.status(int(r["hand_no"]))["status"] not in ("done", "queued", "running")]
        if not todo:
            return {"status": "ok", "queued": 0}
        if not self.server_up():
            return {"status": "error", "message": f"The solver is not running ({self.server}). Start GTOpen, then try again."}
        # jobs of at most self.chunk hands: each is saved when it ends, so the
        # page shows progress and a crash loses one chunk only. A replay shares its deck seed with the hand it replays, and a batch's
        # results are told apart by seed: such hands go in separate jobs
        chunks: List[List[Mapping[str, Any]]] = []
        for record in todo:
            chunk = next((c for c in chunks if len(c) < self.chunk and all(r["deal_seed"] != record["deal_seed"] for r in c)), None)
            if chunk is None:
                chunks.append([record])
            else:
                chunk.append(record)
        with self.lock:
            for chunk in chunks:
                self.seq += 1
                for record in chunk:
                    self.state[int(record["hand_no"])] = {"status": "queued", "at": time.time(), "seq": self.seq}
                self.jobs.put(chunk)
        return {"status": "ok", "queued": len(todo)}

    def _work(self) -> None:
        while True:
            records = self.jobs.get()
            numbers = [int(r["hand_no"]) for r in records]
            with self.lock:
                for no in numbers:
                    self.state[no] = {"status": "running", "at": time.time(), "seq": self.state[no]["seq"], "batch": len(numbers)}
            try:
                grades = self._grade(records)
                self.dir.mkdir(parents=True, exist_ok=True)
                for no, grade in grades.items():
                    (self.dir / f"{no}.json").write_text(json.dumps(grade))
                with self.lock:
                    for no in numbers:
                        self.state.pop(no, None)
            except Exception as error:  # shown on the page; the table keeps running
                with self.lock:
                    for no in numbers:
                        self.state[no] = {"status": "error", "message": str(error), "at": time.time(), "seq": 0}

    def _grade(self, records: List[Mapping[str, Any]]) -> Dict[int, Dict[str, Any]]:
        first = int(records[0]["hand_no"])
        key = str(first) if len(records) == 1 else f"batch_{first}_{len(records)}"
        folder = self.dir / key
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "hands_000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        raw_path = self.dir / f"{key}.raw.json"
        command = [sys.executable, "-m", "engine.solver_check", "--hands", str(folder), "--population", "hero",
                   "--name", f"trainer_{key}", "--max-flops", str(len(records)), "--sample", "first",
                   "--server", self.server, "--out", str(raw_path)]
        if self.gtopen:
            command += ["--gtopen", str(self.gtopen)]
        env = dict(os.environ, PYTHONPATH=str(ENGINE_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        timeout = self.timeout * max(1, len(records) // 4)
        done = subprocess.run(command, cwd=ENGINE_ROOT, env=env, capture_output=True, text=True, timeout=timeout)
        if done.returncode != 0 or not raw_path.exists():
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"solver check failed: {tail[0]}")
        raw = json.loads(raw_path.read_text())
        stamp = time.strftime("%Y-%m-%dT%H:%M:%S")
        if len(records) == 1:
            return {first: dict(grade_rows(raw), graded_at=stamp)}
        grades = {}
        for record in records:
            grade = grade_rows(raw, deal_seed=int(record["deal_seed"]))
            if _saw_flop(record) and not any(d["street"] != "preflop" for d in grade["decisions"]):
                grade["notes"] = ["the flop was not graded (multiway pot, a play the solver almost never makes, or not solved)"]
            grades[int(record["hand_no"])] = dict(grade, graded_at=stamp)
        return grades
