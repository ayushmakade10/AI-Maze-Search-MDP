from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import matplotlib.pyplot as plt


def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() == "none":
        return None
    return float(s)


def to_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    s = str(x).strip()
    if s == "" or s.lower() == "none":
        return None
    return int(float(s))


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def group_mean(rows: List[Dict[str, str]], x_key: str, y_key: str, by_keys: Tuple[str, ...]) -> Dict[Tuple, Dict[int, float]]:
    """
    Returns: {group_tuple -> {x_value -> mean(y)}}
    """
    buckets: Dict[Tuple, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))

    for r in rows:
        g = tuple(r[k] for k in by_keys)
        x = to_int(r[x_key])
        y = to_float(r[y_key])
        if x is None or y is None:
            continue
        buckets[g][x].append(y)

    out: Dict[Tuple, Dict[int, float]] = {}
    for g, xs in buckets.items():
        out[g] = {x: mean(vals) for x, vals in xs.items()}
    return out


def plot_lines(data: Dict[Tuple, Dict[int, float]], title: str, xlabel: str, ylabel: str, out_path: Path) -> None:
    plt.figure()
    for g, series in sorted(data.items(), key=lambda kv: str(kv[0])):
        xs = sorted(series.keys())
        ys = [series[x] for x in xs]
        label = ", ".join(map(str, g))
        plt.plot(xs, ys, marker="o", label=label)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Make plots from results CSV.")
    parser.add_argument("--csv", type=str, default="results/results.csv")
    parser.add_argument("--out", type=str, default="results/plots")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out)
    ensure_dir(out_dir)

    rows = read_rows(csv_path)

    # Split
    search_rows = [r for r in rows if r.get("family") == "search"]
    mdp_rows = [r for r in rows if r.get("family") == "mdp"]

    # -----------------------------
    # SEARCH plots (group by algo)
    # -----------------------------
    # runtime
    data = group_mean(search_rows, x_key="rows", y_key="runtime_ms", by_keys=("algo",))
    plot_lines(data, "Search: Runtime vs Size (mean over seeds)", "maze size (N)", "runtime (ms)",
               out_dir / "search_runtime_vs_size.png")

    # nodes expanded
    data = group_mean(search_rows, x_key="rows", y_key="nodes_expanded", by_keys=("algo",))
    plot_lines(data, "Search: Nodes Expanded vs Size (mean over seeds)", "maze size (N)", "nodes expanded",
               out_dir / "search_nodes_expanded_vs_size.png")

    # path length
    data = group_mean(search_rows, x_key="rows", y_key="path_length", by_keys=("algo",))
    plot_lines(data, "Search: Path Length vs Size (mean over seeds)", "maze size (N)", "path length (steps)",
               out_dir / "search_path_length_vs_size.png")

    # max frontier size
    data = group_mean(search_rows, x_key="rows", y_key="max_frontier_size", by_keys=("algo",))
    plot_lines(data, "Search: Max Frontier Size vs Size (mean over seeds)", "maze size (N)", "max frontier size",
               out_dir / "search_max_frontier_vs_size.png")

    # -----------------------------
    # MDP plots (group by algo + gamma)
    # -----------------------------
    # runtime
    data = group_mean(mdp_rows, x_key="rows", y_key="runtime_ms", by_keys=("algo", "gamma"))
    plot_lines(data, "MDP: Runtime vs Size (mean over seeds)", "maze size (N)", "runtime (ms)",
               out_dir / "mdp_runtime_vs_size.png")

    # states evaluated (nodes_expanded)
    data = group_mean(mdp_rows, x_key="rows", y_key="nodes_expanded", by_keys=("algo", "gamma"))
    plot_lines(data, "MDP: State Updates vs Size (mean over seeds)", "maze size (N)", "state updates",
               out_dir / "mdp_state_updates_vs_size.png")

    # avg steps success (your key MDP path metric)
    data = group_mean(mdp_rows, x_key="rows", y_key="avg_steps_success", by_keys=("algo", "gamma"))
    plot_lines(data, "MDP: Avg Steps (successful rollouts) vs Size", "maze size (N)", "avg steps (success only)",
               out_dir / "mdp_avg_steps_success_vs_size.png")

    # success rate
    data = group_mean(mdp_rows, x_key="rows", y_key="success_rate", by_keys=("algo", "gamma"))
    plot_lines(data, "MDP: Success Rate vs Size (mean over seeds)", "maze size (N)", "success rate",
               out_dir / "mdp_success_rate_vs_size.png")

    # VI iterations
    vi_only = [r for r in mdp_rows if r.get("algo") == "value_iteration"]
    data = group_mean(vi_only, x_key="rows", y_key="vi_iterations", by_keys=("gamma",))
    plot_lines(data, "Value Iteration: Iterations to Converge vs Size", "maze size (N)", "iterations",
               out_dir / "vi_iterations_vs_size.png")

    # PI sweeps and improve iters
    pi_only = [r for r in mdp_rows if r.get("algo") == "policy_iteration"]
    data = group_mean(pi_only, x_key="rows", y_key="pi_eval_sweeps", by_keys=("gamma",))
    plot_lines(data, "Policy Iteration: Evaluation Sweeps vs Size", "maze size (N)", "eval sweeps",
               out_dir / "pi_eval_sweeps_vs_size.png")

    data = group_mean(pi_only, x_key="rows", y_key="pi_improve_iters", by_keys=("gamma",))
    plot_lines(data, "Policy Iteration: Improvement Iterations vs Size", "maze size (N)", "improve iters",
               out_dir / "pi_improve_iters_vs_size.png")

    print(f"Done. Plots saved to: {out_dir}")


if __name__ == "__main__":
    main()
