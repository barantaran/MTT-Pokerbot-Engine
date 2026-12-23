import json
import random
import re
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from engine.cash_session import CashTableConfig
from engine.human_table import HERO, TrainerSession, hand_history, make_handler, walk_hand


def _session(out: Path, lineup=None, seed=7) -> TrainerSession:
    return TrainerSession(
        lineup=lineup or [{"bot": "random", "count": 3}, {"bot": "call", "count": 2}],
        library={},
        cash=CashTableConfig(),
        engine_config={"equity_source": "constant"},
        out_dir=out,
        seed=seed,
    )


def _play(session: TrainerSession, hands: int, rng: random.Random, timeout: float = 60.0) -> list:
    """Drive the hero with random legal actions; return every view the page got."""

    views = []
    deadline = time.time() + timeout
    while len(session.records) < hands and time.time() < deadline:
        view = session.view()
        views.append(view)
        decision = view["decision"]
        if decision:
            pick = rng.random()
            if pick < 0.25:
                session.act("fold")
            elif pick < 0.7 or not decision["can_raise"]:
                session.act("call" if decision["call"] else "check")
            else:
                session.act("raise", rng.uniform(decision["min_to"], decision["max_to"]))
        elif view["hand"] and view["hand"]["finished"]:
            session.deal_next()
        time.sleep(0.002)
    views.append(session.view())
    return views


class HumanTableTests(unittest.TestCase):
    def test_session_plays_hands_and_never_shows_hidden_cards(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = _session(Path(tmp))
            session.start()
            views = _play(session, 40, random.Random(3))
            session.stop()
            session.thread.join(5)
            self.assertIsNone(session.error)
            self.assertGreaterEqual(len(session.records), 40)

            records = [json.loads(line) for line in (Path(tmp) / "hands.jsonl").open()]
            self.assertEqual(len(records), len(session.records))
            self.assertEqual(len({r["deal_seed"] for r in records}), len(records))  # solver_check's hand id
            # chips are conserved and the hero's net is the logged net
            for record in records:
                self.assertEqual(sum(record["nets"]), 0)
                hero_index = [s["name"] for s in record["seats"]].index(HERO)
                self.assertEqual(record["nets"][hero_index], record["hero_net"])
                self.assertIn(HERO, [s["name"] for s in record["seats"]])
            # the hero moves round the table: every position is played
            positions = {next(s["position"] for s in r["seats"] if s["name"] == HERO) for r in records}
            self.assertEqual(positions, {"BTN", "SB", "BB", "UTG", "HJ", "CO"})

            dealt = {}
            for record in records:
                shown = {e["player"] for e in record["events"] if e["type"] == "showdown"}
                for e in record["events"]:
                    if e["type"] == "deal" and e["player"] != HERO and e["player"] not in shown:
                        dealt.setdefault(record["hand_no"], set()).update(e["cards"])
            for view in views:
                hand = view["hand"]
                if not hand:
                    continue
                hidden = dealt.get(hand["no"], set())
                for seat in hand["seats"]:
                    if not seat["hero"] and seat["cards"]:
                        self.assertTrue(hand["finished"], "bot cards shown before the hand ended")
                        self.assertFalse(set(seat["cards"]) & hidden, "a mucked hand was shown")
                self.assertNotIn("tool_event", json.dumps(view))
                self.assertNotIn("cash_reg", json.dumps(view))

            # resuming the folder keeps the numbering and the net
            again = _session(Path(tmp))
            self.assertEqual(again.hand_no, session.records[-1]["hand_no"])
            self.assertEqual(again.hero_net, session.hero_net)
            # and the bots' public read of the hero: the same stats as the
            # table that played the hands, and new hands numbered after them
            self.assertEqual(
                again.table.stats_tracker.player_snapshot(HERO),
                session.table.stats_tracker.player_snapshot(HERO),
            )
            self.assertEqual(
                again.table.stats_tracker.postflop_snapshot(HERO),
                session.table.stats_tracker.postflop_snapshot(HERO),
            )
            self.assertEqual(again.table.hand_id, again.hand_no)

    def test_hand_history_balances(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = _session(Path(tmp), seed=11)
            session.start()
            _play(session, 60, random.Random(5))
            session.stop()
            session.thread.join(5)
            for record in session.records:
                text = hand_history(record, aliases=record["aliases"])
                self.assertTrue(text.startswith("PokerStars Hand #"))
                self.assertIn("*** HOLE CARDS ***", text)
                self.assertIn("Dealt to Hero [", text)
                self.assertIn("*** SUMMARY ***", text)
                money = lambda s: float(s.replace("$", ""))
                # what went in = pot + uncalled; what came out = collected
                state = walk_hand(record["events"])
                total = state["pot"] / 100.0
                uncalled = sum(money(m) for m in re.findall(r"Uncalled bet \((\$[\d.]+)\)", text))
                collected = sum(money(m) for m in re.findall(r"collected (\$[\d.]+) from pot", text))
                pot_line = money(re.search(r"Total pot (\$[\d.]+)", text).group(1))
                self.assertAlmostEqual(pot_line, total - uncalled, places=2)
                self.assertAlmostEqual(collected, pot_line, places=2)
                # each player's net = collected + uncalled returned - chips put in
                by_nick = {}
                for nick, amount in re.findall(r"^(\S+) collected (\$[\d.]+) from pot", text, re.M):
                    by_nick[nick] = by_nick.get(nick, 0.0) + money(amount)
                for seat, net in zip(record["seats"], record["nets"]):
                    name = seat["name"]
                    player = next(p for p in state["players"] if p["name"] == name)
                    back = uncalled if name == state["uncalled_to"] else 0.0
                    got = by_nick.get(record["aliases"][name], 0.0) + back - player["total"] / 100.0
                    self.assertAlmostEqual(got, net / 100.0, places=2, msg=text)

    def test_drills_fix_the_seat_and_replay_a_deal(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = _session(Path(tmp), seed=5)
            session.start()
            rng = random.Random(1)
            try:
                _play(session, 3, rng)
                session.set_drill("seat", "BB")
                _play(session, 9, rng)
                drilled = [r for r in session.records if r.get("drill")]
                self.assertGreaterEqual(len(drilled), 5)
                for record in drilled:
                    self.assertEqual(record["drill"], "seat BB")
                    self.assertEqual(next(s["position"] for s in record["seats"] if s["name"] == HERO), "BB")
                source = session.records[1]
                self.assertEqual(session.set_drill("replay", hands=[source["hand_no"], 999])["left"], 1)
                _play(session, len(session.records) + 3, rng)
                replays = [r for r in session.records if r.get("drill") == f"replay #{source['hand_no']}"]
                self.assertEqual(len(replays), 1)
                replay = replays[0]
                self.assertEqual(replay["deal_seed"], source["deal_seed"])

                def hero_view(record):
                    cards = next(e["cards"] for e in record["events"] if e.get("type") == "deal" and e.get("player") == HERO)
                    return cards, next(s["position"] for s in record["seats"] if s["name"] == HERO)

                self.assertEqual(hero_view(replay), hero_view(source))
                self.assertEqual(session.drill_view()["mode"], "normal")  # back to normal after the queue
                self.assertFalse(session.records[-1].get("drill"))
            finally:
                session.stop()
                session.thread.join(5)

    def test_web_api_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = _session(Path(tmp), seed=2)
            session.start()
            server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            base = f"http://127.0.0.1:{server.server_address[1]}"

            def get(path):
                return json.loads(urllib.request.urlopen(base + path).read())

            def post(path, body):
                req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
                return json.loads(urllib.request.urlopen(req).read())

            try:
                self.assertIn(b"<title>Cash trainer</title>", urllib.request.urlopen(base + "/").read())
                deadline = time.time() + 30
                while len(session.records) < 5 and time.time() < deadline:
                    view = get("/api/state")
                    if view["decision"]:
                        post("/api/action", {"action": "call" if view["decision"]["call"] else "check"})
                    elif view["hand"] and view["hand"]["finished"]:
                        post("/api/next", {})
                    time.sleep(0.01)
                self.assertGreaterEqual(len(session.records), 5)
                post("/api/tag", {"hand_no": 2, "tags": ["review", "bluff-catch"], "note": "check this"})
                rows = get("/api/hands?tag=review")
                self.assertEqual([r["no"] for r in rows], [2])
                text = urllib.request.urlopen(base + "/export/hands.txt?tag=review").read().decode()
                self.assertEqual(text.count("PokerStars Hand #"), 1)
                tags = [json.loads(line) for line in (Path(tmp) / "tags.jsonl").open()]
                self.assertEqual(tags[-1]["tags"], ["bluff-catch", "review"])
            finally:
                session.stop()
                server.shutdown()
                session.thread.join(5)


if __name__ == "__main__":
    unittest.main()
