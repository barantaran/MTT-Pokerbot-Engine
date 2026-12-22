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
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from engine.solver_check import NOISE_BB, PLAYED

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


def grade_rows(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """The page's grade from solver_check output: one row per decision, in
    the order played, and why any street was left out."""
    rows: List[Dict[str, Any]] = []
    for decision in list(raw.get("preflop") or []) + list(raw.get("postflop") or []):
        loss = decision.get("loss")
        if not isinstance(loss, (int, float)):
            continue
        chosen = int(decision["chosen"])
        evs = decision.get("evs") or []
        best = max(range(len(evs)), key=lambda i: evs[i]) if evs else chosen
        mine = decision.get("mine") or []
        in_mix = bool(mine) and (mine[chosen] or 0.0) >= PLAYED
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
            "solver": _mix(decision),
            "loss_bb": round(float(loss), 2),
            "verdict": verdict,
        })
    notes = []
    for key in ("preflop_cuts", "flop_skips", "flop_cuts"):
        for reason, count in (raw.get(key) or {}).items():
            notes.append(NOTES.get(str(reason), str(reason)))
    return {
        "decisions": rows,
        "total_loss_bb": round(sum(r["loss_bb"] for r in rows), 2),
        "notes": notes,
    }


class Grader:
    """Queues grade requests and runs them one at a time on a worker thread."""

    def __init__(self, out_dir: Path, *, server: str = "http://127.0.0.1:3737",
                 gtopen: Optional[Path] = None, timeout: float = 1800.0):
        self.dir = Path(out_dir) / "grades"
        self.server = server.rstrip("/")
        self.gtopen = gtopen
        self.timeout = timeout
        self.lock = threading.Lock()
        self.state: Dict[int, Dict[str, Any]] = {}
        self.seq = 0  # request order, for "hands ahead" in the queue
        self.jobs: "queue.Queue[Mapping[str, Any]]" = queue.Queue()
        self.thread = threading.Thread(target=self._work, name="trainer-grade", daemon=True)
        self.thread.start()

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
                state["ahead"] = sum(1 for s in self.state.values() if s["status"] in ("queued", "running")
                                     and s["seq"] < state["seq"])
        if state["status"] == "running":
            state["seconds"] = round(time.time() - state["at"])
        return state

    def request(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        hand_no = int(record["hand_no"])
        current = self.status(hand_no)
        if current["status"] in ("done", "queued", "running"):
            return current
        if not self.server_up():
            return {"status": "error", "message": f"The solver is not running ({self.server}). Start GTOpen, then try again."}
        with self.lock:
            self.seq += 1
            self.state[hand_no] = {"status": "queued", "at": time.time(), "seq": self.seq}
        self.jobs.put(record)
        return self.status(hand_no)

    def _work(self) -> None:
        while True:
            record = self.jobs.get()
            hand_no = int(record["hand_no"])
            with self.lock:
                self.state[hand_no] = {"status": "running", "at": time.time(), "seq": self.state[hand_no]["seq"]}
            try:
                grade = self._grade(record)
                self.dir.mkdir(parents=True, exist_ok=True)
                (self.dir / f"{hand_no}.json").write_text(json.dumps(grade))
                with self.lock:
                    self.state.pop(hand_no, None)
            except Exception as error:  # shown on the page; the table keeps running
                with self.lock:
                    self.state[hand_no] = {"status": "error", "message": str(error), "at": time.time(), "seq": 0}

    def _grade(self, record: Mapping[str, Any]) -> Dict[str, Any]:
        hand_no = int(record["hand_no"])
        folder = self.dir / str(hand_no)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "hands_000.jsonl").write_text(json.dumps(record) + "\n")
        raw_path = self.dir / f"{hand_no}.raw.json"
        command = [sys.executable, "-m", "engine.solver_check", "--hands", str(folder), "--population", "hero",
                   "--name", f"trainer_{hand_no}", "--max-flops", "1", "--sample", "first",
                   "--server", self.server, "--out", str(raw_path)]
        if self.gtopen:
            command += ["--gtopen", str(self.gtopen)]
        env = dict(os.environ, PYTHONPATH=str(ENGINE_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        done = subprocess.run(command, cwd=ENGINE_ROOT, env=env, capture_output=True, text=True, timeout=self.timeout)
        if done.returncode != 0 or not raw_path.exists():
            tail = (done.stderr or done.stdout or "").strip().splitlines()[-1:] or ["no output"]
            raise RuntimeError(f"solver check failed: {tail[0]}")
        grade = grade_rows(json.loads(raw_path.read_text()))
        grade["graded_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        return grade
