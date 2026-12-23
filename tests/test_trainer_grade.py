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

            def fake(records):
                calls.append([r["hand_no"] for r in records])
                gate.wait(5)
                return {r["hand_no"]: {"decisions": [], "total_loss_bb": 0.0, "notes": []} for r in records}

            grader._grade = fake
            self.assertEqual(grader.request({"hand_no": 3, "deal_seed": 30})["status"], "queued")
            self.assertEqual(grader.request({"hand_no": 4, "deal_seed": 40})["status"], "queued")
            deadline = time.time() + 5
            while grader.status(3)["status"] != "running" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual((grader.status(4)["status"], grader.status(4)["ahead"]), ("queued", 1))
            self.assertEqual(grader.request({"hand_no": 3, "deal_seed": 30})["status"], "running")  # asked twice, run once
            gate.set()
            while grader.status(4)["status"] != "done" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(calls, [[3], [4]])
            self.assertTrue((Path(tmp) / "grades" / "3.json").exists())
            self.assertEqual(Grader(Path(tmp)).status(3)["status"], "done")  # read back after a restart

    def test_solver_down_and_failure_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            grader = Grader(Path(tmp), server="http://127.0.0.1:9")
            down = grader.request({"hand_no": 1, "deal_seed": 10})
            self.assertEqual(down["status"], "error")
            self.assertIn("not running", down["message"])
            grader.server_up = lambda: True

            def boom(records):
                raise RuntimeError("solver check failed: x")

            grader._grade = boom
            grader.request({"hand_no": 1, "deal_seed": 10})
            deadline = time.time() + 5
            while grader.status(1)["status"] != "error" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(grader.status(1)["message"], "solver check failed: x")


class OffLineTests(unittest.TestCase):
    def test_hand_folded_earlier_is_graded_by_ev_not_by_the_untrained_mix(self):
        row = {"street": 2, "node": "river facing bet", "combo": "5h5c", "board": ["As", "9s", "4h", "Js", "7d"],
               "pot": 63.8, "actions": [{"label": "Fold"}, {"label": "Call"}], "freqs": [0.47, 0.53],
               "mine": [0.5, 0.5], "chosen": 1, "evs": [0.0, -12.3], "loss": 12.3, "held": 0.0, "hand": "t-5-0-Hero"}
        graded = grade_rows({"postflop": [row]})["decisions"][0]
        self.assertEqual(graded["verdict"], "mistake")
        self.assertIn("off the solver's line", graded["solver"])
        trained = grade_rows({"postflop": [dict(row, held=0.4)]})["decisions"][0]
        self.assertEqual(trained["verdict"], "ok")


class AutoGradeTests(unittest.TestCase):
    def test_auto_grade_switch_is_kept_and_grades_finished_hands(self):
        with tempfile.TemporaryDirectory() as tmp:
            grader = Grader(Path(tmp))
            asked = []
            grader.request = lambda record: asked.append(record["hand_no"])
            grader.on_finish({"hand_no": 1})
            grader.on_finish({"hand_no": 2, "drill": "replay #1"})
            self.assertEqual(asked, [2])  # off: only replays
            grader.set_auto(True)
            grader.on_finish({"hand_no": 3})
            self.assertEqual(asked, [2, 3])
            self.assertTrue(Grader(Path(tmp)).auto)  # kept across restarts
            self.assertTrue(grader.summary()["auto"])


class BatchTests(unittest.TestCase):
    def test_batch_split_by_seed_and_replays_apart(self):
        with tempfile.TemporaryDirectory() as tmp:
            grader = Grader(Path(tmp))
            grader.server_up = lambda: True
            gate, calls = threading.Event(), []

            def fake(records):
                calls.append([r["hand_no"] for r in records])
                gate.wait(5)
                return {r["hand_no"]: {"decisions": [], "total_loss_bb": 0.0, "notes": []} for r in records}

            grader._grade = fake
            hands = [{"hand_no": 1, "deal_seed": 11}, {"hand_no": 2, "deal_seed": 22}, {"hand_no": 3, "deal_seed": 11}]
            self.assertEqual(grader.request_many(hands), {"status": "ok", "queued": 3})
            self.assertEqual(grader.request_many(hands), {"status": "ok", "queued": 0})  # already queued
            gate.set()
            deadline = time.time() + 5
            while len(grader.graded()) < 3 and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(calls, [[1, 2], [3]])  # hand 3 replays hand 1's deal: its own job
            self.assertEqual(grader.summary()["graded"], 3)

    def test_big_batch_runs_in_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            grader = Grader(Path(tmp))
            grader.server_up = lambda: True
            grader.chunk = 2
            calls = []

            def fake(records):
                calls.append([r["hand_no"] for r in records])
                return {r["hand_no"]: {"decisions": [], "total_loss_bb": 0.0, "notes": []} for r in records}

            grader._grade = fake
            grader.request_many([{"hand_no": n, "deal_seed": 100 + n} for n in range(1, 6)])
            deadline = time.time() + 5
            while len(grader.graded()) < 5 and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(calls, [[1, 2], [3, 4], [5]])

    def test_grade_rows_picks_one_hand_of_a_batch(self):
        raw = {"preflop": [dict(RAW["preflop"][0], hand="t-111-0"), dict(RAW["preflop"][0], hand="t-222-0", loss=0.5)],
               "postflop": [dict(RAW["postflop"][0], hand="t-222-0-Hero")], "flop_skips": {"multiway flop": 3}}
        one = grade_rows(raw, deal_seed=222)
        self.assertEqual(len(one["decisions"]), 2)
        self.assertAlmostEqual(one["total_loss_bb"], 10.14)
        self.assertEqual(one["notes"], [])  # a batch's skip counts are not per hand
        self.assertEqual(len(grade_rows(raw, deal_seed=111)["decisions"]), 1)


class MistakeHandsTests(unittest.TestCase):
    def test_costliest_first_and_threshold(self):
        with tempfile.TemporaryDirectory() as tmp:
            grades = Path(tmp) / "grades"
            grades.mkdir()
            def write(no, losses):
                rows = [{"loss_bb": l, "verdict": "mistake" if l >= 1 else "small"} for l in losses]
                (grades / f"{no}.json").write_text(json.dumps({"decisions": rows}))
            write(3, [0.4]); write(7, [2.0, 0.1]); write(9, [9.6]); write(11, [1.0])
            (grades / "9.raw.json").write_text("{}")
            grader = Grader(Path(tmp))
            self.assertEqual(grader.mistake_hands(), [9, 7, 11])
            self.assertEqual(grader.mistake_hands(min_loss_bb=5), [9])


class GradeApiTests(unittest.TestCase):
    def test_grade_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            class FakeSession:
                tags = {}

                def record(self, no):
                    return {"hand_no": no, "deal_seed": 50} if no == 5 else None

            grader = Grader(Path(tmp))
            grader.server_up = lambda: True
            grader._grade = lambda records: {r["hand_no"]: {"decisions": [], "total_loss_bb": 0.0, "notes": []} for r in records}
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
