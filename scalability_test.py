"""
Minimax scalability test for Connect4.

Runs full-depth minimax (with and without alpha-beta pruning) on the initial
Connect4 board position and reports:
  - Nodes visited within the time budget
  - Time taken (or "timed out" if budget exceeded)
  - Comparison between plain minimax and alpha-beta pruning

This demonstrates that full-depth minimax is intractable for Connect4 and
motivates the use of depth-limited search (depth=5) with a heuristic.

Usage:
    python scalability_test.py --timeout 1800    # 30 minutes per variant
    python scalability_test.py --timeout 60      # quick 60-second test
    python scalability_test.py --depths 1 2 3 4 5 6  # depth-limited comparison
"""
import argparse
import json
import os
import sys
import threading
import time
from typing import Optional

sys.path.insert(0, os.path.dirname(__file__))

from games.connect4 import Connect4
from agents.minimax import MinimaxAgent


# ------------------------------------------------------------------
# Cancellable minimax runner (thread-based)
# ------------------------------------------------------------------

def run_minimax_timed(
    use_alpha_beta: bool,
    max_depth: Optional[int],
    timeout_seconds: float,
) -> dict:
    """
    Run minimax on the initial Connect4 position within a time budget.

    The MinimaxAgent's built-in timeout mechanism raises _TimeoutException
    internally when the budget is exceeded, so the thread terminates cleanly.

    Returns dict with: nodes_visited, elapsed_seconds, timed_out, move.
    """
    game = Connect4()
    agent = MinimaxAgent(
        use_alpha_beta=use_alpha_beta,
        max_depth=max_depth,
        timeout_seconds=timeout_seconds,
    )

    result = {
        "nodes_visited": 0,
        "elapsed_seconds": 0.0,
        "timed_out": False,
        "move": None,
        "use_alpha_beta": use_alpha_beta,
        "max_depth": max_depth,
    }

    t0 = time.time()
    move = agent.select_action(game, player=1)
    elapsed = time.time() - t0

    result["nodes_visited"] = agent.nodes_visited
    result["elapsed_seconds"] = elapsed
    result["timed_out"] = agent.timed_out
    result["move"] = move

    return result


# ------------------------------------------------------------------
# Depth-sweep experiment
# ------------------------------------------------------------------

def run_depth_sweep(
    depths: list,
    timeout_per_depth: float = 30.0,
) -> dict:
    """
    For each depth in `depths`, run both plain and alpha-beta minimax and
    record nodes_visited and elapsed time.
    """
    results = {}

    for d in depths:
        print(f"\n  Depth = {d}")
        row = {}

        for ab in [False, True]:
            label = "alpha_beta" if ab else "plain"
            print(f"    Running {label} minimax (timeout={timeout_per_depth}s)...", end=" ", flush=True)
            res = run_minimax_timed(
                use_alpha_beta=ab,
                max_depth=d,
                timeout_seconds=timeout_per_depth,
            )
            row[label] = res
            to_str = " [TIMED OUT]" if res["timed_out"] else ""
            print(
                f"nodes={res['nodes_visited']:,}  "
                f"time={res['elapsed_seconds']:.2f}s{to_str}"
            )

        results[str(d)] = row

    return results


# ------------------------------------------------------------------
# Full-depth (unbounded) scalability test
# ------------------------------------------------------------------

def run_full_depth_test(timeout_seconds: float) -> dict:
    """
    Run full-depth (no depth limit) minimax on Connect4 for up to `timeout_seconds`.
    This will always time out — the purpose is to measure nodes/second throughput.
    """
    print(f"\n  Running FULL-DEPTH minimax (timeout={timeout_seconds}s)...")
    results = {}

    for ab in [False, True]:
        label = "alpha_beta" if ab else "plain"
        print(f"    {label}...", end=" ", flush=True)
        res = run_minimax_timed(
            use_alpha_beta=ab,
            max_depth=None,
            timeout_seconds=timeout_seconds,
        )
        results[label] = res
        to_str = " [TIMED OUT]" if res["timed_out"] else ""
        print(
            f"nodes={res['nodes_visited']:,}  "
            f"time={res['elapsed_seconds']:.2f}s  "
            f"nodes/sec={res['nodes_visited']/max(res['elapsed_seconds'], 1e-9):.0f}{to_str}"
        )

    return results


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Minimax scalability test for Connect4")
    p.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="Time budget in seconds for the full-depth experiment (default: 1800 = 30min).",
    )
    p.add_argument(
        "--depths",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5, 6, 7],
        help="Depth levels for the depth-sweep experiment.",
    )
    p.add_argument(
        "--depth-timeout",
        type=float,
        default=30.0,
        help="Per-depth time budget in seconds (default: 30).",
    )
    p.add_argument(
        "--skip-full",
        action="store_true",
        help="Skip the full-depth (unbounded) test (very slow without this flag).",
    )
    p.add_argument(
        "--save",
        type=str,
        default="results/scalability_results.json",
        help="Path to save results JSON.",
    )
    args = p.parse_args()

    print("=" * 60)
    print("  Connect4 Minimax Scalability Test")
    print("=" * 60)

    all_results = {}

    # Depth sweep
    print("\n[1] Depth-limited minimax comparison")
    print(f"    Depths: {args.depths}  |  timeout/depth: {args.depth_timeout}s")
    all_results["depth_sweep"] = run_depth_sweep(args.depths, args.depth_timeout)

    # Full-depth test (optional)
    if not args.skip_full:
        print(f"\n[2] Full-depth minimax (budget = {args.timeout}s per variant)")
        print("    This will run for the entire timeout duration.")
        all_results["full_depth"] = run_full_depth_test(args.timeout)
    else:
        print("\n[2] Skipping full-depth test (--skip-full specified).")

    # Save results
    os.makedirs("results", exist_ok=True)
    with open(args.save, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {args.save}")

    # Summary
    print("\n" + "=" * 60)
    print("  SUMMARY: Depth-sweep node counts")
    print("  {:>6}  {:>20}  {:>20}  {:>10}".format(
        "Depth", "Plain nodes", "AB nodes", "AB speedup"
    ))
    print("  " + "-" * 58)
    for d_str, row in all_results.get("depth_sweep", {}).items():
        plain_n = row["plain"]["nodes_visited"]
        ab_n = row["alpha_beta"]["nodes_visited"]
        speedup = plain_n / max(ab_n, 1)
        plain_to = "[TO]" if row["plain"]["timed_out"] else ""
        ab_to = "[TO]" if row["alpha_beta"]["timed_out"] else ""
        print(f"  {int(d_str):>6}  {plain_n:>16,}{plain_to:>4}  {ab_n:>16,}{ab_to:>4}  {speedup:>10.1f}x")
    print("=" * 60)


if __name__ == "__main__":
    main()
