from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.maze.generator import generate_maze

from src.search.bfs import bfs
from src.search.dfs import dfs
from src.search.astar import astar
from src.search.heuristics import manhattan, euclidean

from src.mdp.mdp_model import MazeMDP
from src.mdp.value_iteration import value_iteration
from src.mdp.policy_iteration import policy_iteration


# -----------------------------
# Helpers
# -----------------------------
def parse_int_list(s: str) -> List[int]:
    s = s.strip()
    if not s:
        return []
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_float_list(s: str) -> List[float]:
    s = s.strip()
    if not s:
        return []
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def safe_get(d: Optional[dict], key: str, default=None):
    if not d:
        return default
    return d.get(key, default)


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_csv_header(path: Path, fieldnames: List[str]) -> None:
    ensure_parent(path)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()


def append_csv_row(path: Path, fieldnames: List[str], row: Dict[str, Any]) -> None:
    # keep only known keys + fill missing with None
    out = {k: row.get(k, None) for k in fieldnames}
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writerow(out)


# -----------------------------
# Main experiment runner
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Run full experiments and write results CSV.")
    parser.add_argument("--sizes", type=str, default="10,25,50", help="comma-separated sizes, e.g. 10,25,50")
    parser.add_argument("--seeds", type=str, default="0,1,2,3,4", help="comma-separated seeds, e.g. 0,1,2,3,4")
    parser.add_argument("--out", type=str, default="results/results.csv", help="CSV output path")
    parser.add_argument("--braid", type=float, default=0.10)

    # MDP sweeps
    parser.add_argument("--gammas", type=str, default="0.90,0.95,0.99")
    parser.add_argument("--rollouts", type=int, default=50)
    parser.add_argument("--rollout_seed", type=int, default=0)

    # MDP params
    parser.add_argument("--step_cost", type=float, default=-0.04)
    parser.add_argument("--goal_reward", type=float, default=1.0)
    parser.add_argument("--p_intended", type=float, default=0.8)
    parser.add_argument("--p_left", type=float, default=0.1)
    parser.add_argument("--p_right", type=float, default=0.1)

    # Convergence
    parser.add_argument("--vi_epsilon", type=float, default=1e-4)
    parser.add_argument("--pi_eval_epsilon", type=float, default=1e-3)

    # Safety cap for rollouts (prevents infinite loops if something goes wrong)
    parser.add_argument("--max_steps", type=int, default=10_000)

    args = parser.parse_args()

    sizes = parse_int_list(args.sizes)
    seeds = parse_int_list(args.seeds)
    gammas = parse_float_list(args.gammas)

    out_csv = Path(args.out)

    algos_search = ["bfs", "dfs", "astar_h1", "astar_h2"]
    algos_mdp = ["value_iteration", "policy_iteration"]

    # CSV schema (fixed)
    fieldnames = [
        # identifiers
        "algo", "family",
        "rows", "cols", "seed", "braid",

        # general metrics
        "runtime_ms", "nodes_expanded", "max_frontier_size",

        # path metrics
        "path_length",                 # search: exact, mdp: avg_steps_success
        "success_rate",                # mdp only
        "avg_steps_success",           # mdp only
        "std_steps_success",           # mdp only
        "avg_return",                  # mdp only

        # MDP parameters
        "gamma", "step_cost", "goal_reward",
        "p_intended", "p_left", "p_right",
        "rollouts", "rollout_seed",

        # VI/PI internals
        "vi_iterations", "vi_epsilon",
        "pi_improve_iters", "pi_eval_sweeps", "pi_eval_epsilon",
    ]

    # Create fresh CSV
    write_csv_header(out_csv, fieldnames)

    total_runs = 0

    for n in sizes:
        rows, cols = n, n  # square mazes (as you want)
        for seed in seeds:
            # build maze once per (size, seed) so all algorithms compare fairly
            maze = generate_maze(rows=rows, cols=cols, seed=seed, braid=args.braid)

            # ---------- Search algorithms ----------
            for algo in algos_search:
                if algo == "bfs":
                    res = bfs(maze)
                    algo_name = res.algo
                elif algo == "dfs":
                    res = dfs(maze)
                    algo_name = res.algo
                elif algo == "astar_h1":
                    res = astar(maze, manhattan, "astar_h1_manhattan")
                    algo_name = res.algo
                elif algo == "astar_h2":
                    res = astar(maze, euclidean, "astar_h2_euclidean")
                    algo_name = res.algo
                else:
                    raise ValueError("Unknown search algo")

                row = {
                    "algo": algo_name,
                    "family": "search",
                    "rows": rows,
                    "cols": cols,
                    "seed": seed,
                    "braid": args.braid,
                    "runtime_ms": res.runtime_ms,
                    "nodes_expanded": res.nodes_expanded,
                    "max_frontier_size": res.max_frontier_size,
                    "path_length": res.path_length,
                }
                append_csv_row(out_csv, fieldnames, row)
                total_runs += 1

            # ---------- MDP algorithms (gamma sweep) ----------
            for gamma in gammas:
                mdp = MazeMDP(
                    maze=maze,
                    gamma=gamma,
                    step_cost=args.step_cost,
                    goal_reward=args.goal_reward,
                    p_intended=args.p_intended,
                    p_left=args.p_left,
                    p_right=args.p_right,
                )

                # Value Iteration
                vi_res, vi_policy = value_iteration(mdp, epsilon=args.vi_epsilon)
                vi_roll = mdp.rollout_policy(
                    policy=vi_policy,
                    episodes=args.rollouts,
                    rollout_seed=args.rollout_seed,
                    max_steps=args.max_steps,
                )
                vi_row = {
                    "algo": vi_res.algo,
                    "family": "mdp",
                    "rows": rows,
                    "cols": cols,
                    "seed": seed,
                    "braid": args.braid,
                    "runtime_ms": vi_res.runtime_ms,
                    "nodes_expanded": vi_res.nodes_expanded,
                    "max_frontier_size": None,

                    # path metric for MDP = avg steps on successful episodes
                    "path_length": vi_roll["avg_steps_success"],

                    "success_rate": vi_roll["success_rate"],
                    "avg_steps_success": vi_roll["avg_steps_success"],
                    "std_steps_success": vi_roll["std_steps_success"],
                    "avg_return": vi_roll["avg_return"],

                    "gamma": gamma,
                    "step_cost": args.step_cost,
                    "goal_reward": args.goal_reward,
                    "p_intended": args.p_intended,
                    "p_left": args.p_left,
                    "p_right": args.p_right,
                    "rollouts": args.rollouts,
                    "rollout_seed": args.rollout_seed,

                    "vi_iterations": safe_get(vi_res.extra, "iterations"),
                    "vi_epsilon": args.vi_epsilon,
                }
                append_csv_row(out_csv, fieldnames, vi_row)
                total_runs += 1

                # Policy Iteration
                pi_res, pi_policy = policy_iteration(mdp, eval_epsilon=args.pi_eval_epsilon)
                pi_roll = mdp.rollout_policy(
                    policy=pi_policy,
                    episodes=args.rollouts,
                    rollout_seed=args.rollout_seed,
                    max_steps=args.max_steps,
                )
                pi_row = {
                    "algo": pi_res.algo,
                    "family": "mdp",
                    "rows": rows,
                    "cols": cols,
                    "seed": seed,
                    "braid": args.braid,
                    "runtime_ms": pi_res.runtime_ms,
                    "nodes_expanded": pi_res.nodes_expanded,
                    "max_frontier_size": None,

                    "path_length": pi_roll["avg_steps_success"],

                    "success_rate": pi_roll["success_rate"],
                    "avg_steps_success": pi_roll["avg_steps_success"],
                    "std_steps_success": pi_roll["std_steps_success"],
                    "avg_return": pi_roll["avg_return"],

                    "gamma": gamma,
                    "step_cost": args.step_cost,
                    "goal_reward": args.goal_reward,
                    "p_intended": args.p_intended,
                    "p_left": args.p_left,
                    "p_right": args.p_right,
                    "rollouts": args.rollouts,
                    "rollout_seed": args.rollout_seed,

                    "pi_improve_iters": safe_get(pi_res.extra, "improve_iters"),
                    "pi_eval_sweeps": safe_get(pi_res.extra, "eval_sweeps"),
                    "pi_eval_epsilon": args.pi_eval_epsilon,
                }
                append_csv_row(out_csv, fieldnames, pi_row)
                total_runs += 1

    print(f"Done. Wrote {total_runs} rows to: {out_csv}")


if __name__ == "__main__":
    main()
