"""Build the preflop games spot_review uses for limped pots.

The base game (bot sizes, 6-max 100bb) has no limps, and an equilibrium
solve with limps allowed almost never limps from UTG-BTN, so its answers
behind a limp would sit on near-zero reach. Here one seat at a time plays a
measured limper model (GTOpen's data archetypes) while every other seat is
solved against it:

    1. <base>_limp            the base config with limps on, solved unlocked
    2. <base>_limp_vs_<POS>   the same game with POS playing the limper model

    python -m engine.limp_games --positions UTG HJ CO BTN

The leaf-net refresh (every PREFLOP_LEAF_REFRESH iterations, and before a
gap check) runs on the CPU and dominates: start the server with
SOLVER_THREADS=24 (all logical CPUs; the default is half) for ~125 s per
refresh instead of ~190 s. Keep the refresh at its default 50: at 100 the
600-iteration games ended at gap 0.09-0.11 instead of 0.02-0.03. On a laptop
RTX 5060 + 24-thread CPU, 600 iterations then take ~38 min.
"""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, List

from engine.solver_check import LAB_POSITIONS, Server
from engine.spot_review import LIMP_MODEL, limp_save_name


def wait(server: Server, every: float = 60.0) -> Dict[str, Any]:
    while True:
        status = server.call("GET", "/api/preflop/status")
        if status.get("state") != "running":
            return status
        print(f"  {time.strftime('%H:%M')} iteration {status.get('iteration')} gap {status.get('gap_total', 0):.4f}",
              flush=True)
        time.sleep(every)


def solve(server: Server, iterations: int, target: float) -> Dict[str, Any]:
    # One gap check, at the end: each check first refreshes the leaf net on
    # the CPU (~2 min at 24 threads on the limp tree), so checks along the
    # way only slow the solve.
    server.call("POST", "/api/preflop/solve",
                {"iterations": iterations, "target_gap": target, "check_every": iterations})
    return wait(server)


def build_base(server: Server, base: str, iterations: int, target: float) -> None:
    server.call("POST", "/api/preflop/load", {"name": base})
    config = server.call("GET", "/api/preflop/session")["config"]
    config["limp"] = True
    server.call("POST", "/api/preflop/spot", config)
    status = solve(server, iterations, target)
    print(f"{base}_limp: iteration {status.get('iteration')} gap {status.get('gap_total', 0):.4f}", flush=True)
    server.call("POST", "/api/preflop/save", {"name": f"{base}_limp"})


def build_vs(server: Server, base: str, position: str, model: Dict[str, Any], iterations: int, target: float) -> None:
    server.call("POST", "/api/preflop/load", {"name": f"{base}_limp"})
    seat = LAB_POSITIONS.index(position)
    profile = server.call("POST", "/api/preflop/generate",
                          {"seat": seat, "stats": model["stats"], "name": model["name"]})["profile"]
    seats: List[Dict[str, Any]] = [{"frozen": False, "profile": None} for _ in LAB_POSITIONS]
    seats[seat]["profile"] = profile
    server.call("POST", "/api/preflop/table", {"seats": seats})
    status = solve(server, iterations, target)
    name = limp_save_name(base, position)
    print(f"{name}: iteration {status.get('iteration')} gap {status.get('gap_total', 0):.4f}", flush=True)
    server.call("POST", "/api/preflop/save", {"name": name})


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", default="http://127.0.0.1:3737")
    parser.add_argument("--base", default="bot_sizes_6max_100bb")
    parser.add_argument("--positions", nargs="+", default=["UTG", "HJ", "CO", "BTN"], choices=LAB_POSITIONS[:5])
    parser.add_argument("--model", default=LIMP_MODEL, help="GTOpen archetype the limper plays")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--target", type=float, default=0.02, help="stop at this summed gap (bb)")
    args = parser.parse_args(argv)

    server = Server(args.server)
    model = next((a for a in server.call("GET", "/api/preflop/archetypes") if a["name"] == args.model), None)
    if model is None:
        raise SystemExit(f"no archetype named {args.model}")
    saves = set(server.call("GET", "/api/preflop/saves") or [])
    if f"{args.base}_limp" not in saves:
        build_base(server, args.base, args.iterations, args.target)
    for position in args.positions:
        if limp_save_name(args.base, position) in saves:
            continue
        build_vs(server, args.base, position, model, args.iterations, args.target)
    server.call("POST", "/api/preflop/load", {"name": args.base})


if __name__ == "__main__":
    main()
