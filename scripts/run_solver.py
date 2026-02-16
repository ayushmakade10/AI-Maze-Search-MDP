from __future__ import annotations
import argparse

from src.maze.generator import generate_maze
from src.common.utils import render_maze_ascii

from src.search.bfs import bfs
from src.search.dfs import dfs
from src.search.astar import astar
from src.search.heuristics import manhattan, euclidean

from src.mdp.mdp_model import MazeMDP
from src.mdp.value_iteration import value_iteration
from src.mdp.policy_iteration import policy_iteration


def print_metrics(res):
    print("\n--- Metrics ---")
    print(f"algo={res.algo}")
    print(f"path_length={res.path_length}")
    print(f"nodes_expanded={res.nodes_expanded}")
    print(f"runtime_ms={res.runtime_ms:.3f}")
    if res.max_frontier_size is not None:
        print(f"max_frontier_size={res.max_frontier_size}")
    if res.extra:
        for k, v in res.extra.items():
            print(f"{k}={v}")


def main():
    parser = argparse.ArgumentParser(description="Run one solver once.")
    parser.add_argument("--algo", type=str, default="print",
                        help="print, bfs, dfs, astar_h1, astar_h2, value_iteration, policy_iteration")

    parser.add_argument("--rows", type=int, default=25)
    parser.add_argument("--cols", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--braid", type=float, default=0.10)

    # MDP params (locked defaults, but overridable)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--step_cost", type=float, default=-0.04)
    parser.add_argument("--goal_reward", type=float, default=1.0)

    # Slip (stochastic transitions)
    parser.add_argument("--p_intended", type=float, default=0.8)
    parser.add_argument("--p_left", type=float, default=0.1)
    parser.add_argument("--p_right", type=float, default=0.1)

    # VI / PI convergence knobs
    parser.add_argument("--epsilon", type=float, default=1e-4, help="VI convergence threshold")
    parser.add_argument("--eval_epsilon", type=float, default=1e-3, help="PI evaluation threshold")

    # Stochastic evaluation
    parser.add_argument("--rollouts", type=int, default=50)
    parser.add_argument("--rollout_seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=10_000)

    args = parser.parse_args()

    maze = generate_maze(rows=args.rows, cols=args.cols, seed=args.seed, braid=args.braid)

    if args.algo == "print":
        print(render_maze_ascii(maze))
        return

    if args.algo == "bfs":
        res = bfs(maze)
        print(render_maze_ascii(maze, path=res.path))
        print_metrics(res)
        return

    if args.algo == "dfs":
        res = dfs(maze)
        print(render_maze_ascii(maze, path=res.path))
        print_metrics(res)
        return

    if args.algo == "astar_h1":
        res = astar(maze, manhattan, "astar_h1_manhattan")
        print(render_maze_ascii(maze, path=res.path))
        print_metrics(res)
        return

    if args.algo == "astar_h2":
        res = astar(maze, euclidean, "astar_h2_euclidean")
        print(render_maze_ascii(maze, path=res.path))
        print_metrics(res)
        return

    # -------------------------
    # MDP solvers + stochastic rollouts
    # -------------------------
    if args.algo in ("value_iteration", "policy_iteration"):
        mdp = MazeMDP(
            maze=maze,
            gamma=args.gamma,
            step_cost=args.step_cost,
            goal_reward=args.goal_reward,
            p_intended=args.p_intended,
            p_left=args.p_left,
            p_right=args.p_right,
        )

        if args.algo == "value_iteration":
            res, policy = value_iteration(mdp, epsilon=args.epsilon)
        else:
            res, policy = policy_iteration(mdp, eval_epsilon=args.eval_epsilon)

        rollout_stats = mdp.rollout_policy(
            policy=policy,
            episodes=args.rollouts,
            rollout_seed=args.rollout_seed,
            max_steps=args.max_steps,
        )

        # Use episode-0 path for visualization
        example_path = rollout_stats["example_path"]
        res.path = example_path
        res.path_length = None if example_path is None else max(0, len(example_path) - 1)

        # Add rollout stats into extra
        res.extra = res.extra or {}
        res.extra.update({
            "gamma": mdp.gamma,
            "step_cost": mdp.step_cost,
            "goal_reward": mdp.goal_reward,
            "p_intended": mdp.p_intended,
            "p_left": mdp.p_left,
            "p_right": mdp.p_right,
            "rollouts": rollout_stats["episodes"],
            "success_rate": rollout_stats["success_rate"],
            "avg_steps_success": rollout_stats["avg_steps_success"],
            "std_steps_success": rollout_stats["std_steps_success"],
            "avg_return": rollout_stats["avg_return"],
        })

        print(render_maze_ascii(maze, path=res.path))
        print_metrics(res)
        return

    raise ValueError("Unknown --algo. Use: print, bfs, dfs, astar_h1, astar_h2, value_iteration, policy_iteration")


if __name__ == "__main__":
    main()
