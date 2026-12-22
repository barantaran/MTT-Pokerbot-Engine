import json
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from engine.human_table import make_handler
from engine.trainer_grade import Grader, grade_rows

RAW = {
    "preflop": [
        {"street": "pre", "pos": "CO", "spot": "RFI", "cls": "QJs", "actions": ["Fold", "Raise 2.5"],
         "mine": [0.0, 1.0], "chosen": 1, "evs": [0.0, 0.46], "loss": 0.0},
    ],
    "postflop": [
        {"street": 2, "node": "river can bet", "combo": "JhQh", "board": ["5h", "9c", "2s", "6d", "Js"], "pot": 29.88,
         "actions": [{"kind": "check", "label": "Check"}, {"kind": "bet", "label": "Bet 22.41 (75%)"}],
         "mine": [0.001, 0.999], "chosen": 0, "evs": [28.65, 38.29], "loss": 9.64},
        {"street": 0, "node": "flop facing bet", "combo": "Ac6h", "board": ["Ts", "4d", "9s"], "pot": 6.5,
         "actions": [{"kind": "fold", "label": "Fold"}, {"kind": "call", "label": "Call"}],
         "mine": [0.7, 0.3], "chosen": 1, "evs": [0.0, -0.1], "loss": 0.1},
        {"street": 1, "node": "turn can bet", "combo": "Ac6h", "actions": [], "chosen": 0, "loss": None},
    ],
    "flop_skips": {"multiway flop": 1},
}


class GradeRowsTests(unittest.TestCase):
    def test_rows_verdicts_and_notes(self):
        grade = grade_rows(RAW)
        rows = grade["decisions"]
        self.assertEqual(len(rows), 3)  # the unscored turn decision is left out
        pre, river, flop = rows
        self.assertEqual((pre["street"], pre["spot"], pre["played"], pre["verdict"]), ("preflop", "CO RFI", "Raise 2.5", "ok"))
        self.assertEqual((river["street"], river["spot"], river["board"]), ("river", "can bet", "5h9c2s6dJs"))
        self.assertEqual((river["played"], river["best"], river["verdict"]), ("Check", "Bet 22.41 (75%)", "mistake"))
        self.assertEqual(river["solver"], "Bet 22.41 (75%) 100%")
        self.assertEqual(flop["verdict"], "ok")  # the solver calls 30% with it: in its mix
        self.assertAlmostEqual(grade["total_loss_bb"], 9.74)
        self.assertEqual(len(grade["notes"]), 1)
        self.assertIn("multiway", grade["notes"][0])


class GraderTests(unittest.TestCase):
    def test_queue_runs_once_and_keeps_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            grader = Grader(Path(tmp))
            grader.server_up = lambda: True
            gate, calls = threading.Event(), []

            def fake(record):
                calls.append(record["hand_no"])
                gate.wait(5)
                return {"decisions": [], "total_loss_bb": 0.0, "notes": []}

            grader._grade = fake
            self.assertEqual(grader.request({"hand_no": 3})["status"], "queued")
            self.assertEqual(grader.request({"hand_no": 4})["status"], "queued")
            deadline = time.time() + 5
            while grader.status(3)["status"] != "running" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual((grader.status(4)["status"], grader.status(4)["ahead"]), ("queued", 1))
            self.assertEqual(grader.request({"hand_no": 3})["status"], "running")  # asked twice, run once
            gate.set()
            while grader.status(4)["status"] != "done" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(calls, [3, 4])
            self.assertTrue((Path(tmp) / "grades" / "3.json").exists())
            self.assertEqual(Grader(Path(tmp)).status(3)["status"], "done")  # read back after a restart

    def test_solver_down_and_failure_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            grader = Grader(Path(tmp), server="http://127.0.0.1:9")
            down = grader.request({"hand_no": 1})
            self.assertEqual(down["status"], "error")
            self.assertIn("not running", down["message"])
            grader.server_up = lambda: True

            def boom(record):
                raise RuntimeError("solver check failed: x")

            grader._grade = boom
            grader.request({"hand_no": 1})
            deadline = time.time() + 5
            while grader.status(1)["status"] != "error" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(grader.status(1)["message"], "solver check failed: x")


class GradeApiTests(unittest.TestCase):
    def test_grade_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            class FakeSession:
                tags = {}

                def record(self, no):
                    return {"hand_no": no} if no == 5 else None

            grader = Grader(Path(tmp))
            grader.server_up = lambda: True
            grader._grade = lambda record: {"decisions": [], "total_loss_bb": 0.0, "notes": []}
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeSession(), grader))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"

            def post(body):
                req = urllib.request.Request(base + "/api/grade", json.dumps(body).encode(), {"Content-Type": "application/json"})
                try:
                    return json.loads(urllib.request.urlopen(req).read())
                except urllib.error.HTTPError as error:
                    return json.loads(error.read())

            try:
                self.assertEqual(post({"hand_no": 99})["status"], "error")
                self.assertIn(post({"hand_no": 5})["status"], ("queued", "running", "done"))
                deadline = time.time() + 5
                while time.time() < deadline:
                    state = json.loads(urllib.request.urlopen(base + "/api/grade?no=5").read())
                    if state["status"] == "done":
                        break
                    time.sleep(0.01)
                self.assertEqual(state["status"], "done")
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
