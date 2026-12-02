import os
import sys
import json
import glob
import math
import random
import argparse
from collections import Counter
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# ==========================================
# 1. GRAPH-THEORETIC INVARIANTS (PURE NUMPY)
# ==========================================
def shortest_path_matrix(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    dist = np.full((n, n), n + 1, dtype=int)
    for src in range(n):
        dist[src, src] = 0
        q = [src]
        head = 0
        while head < len(q):
            u = q[head]
            head += 1
            for v in range(n):
                if adj[u, v] == 1 and dist[src, v] > dist[src, u] + 1:
                    dist[src, v] = dist[src, u] + 1
                    q.append(v)
    return dist


def algebraic_connectivity(adj: np.ndarray) -> float:
    """Computes second-smallest eigenvalue (Fiedler value / spectral gap) of the Laplacian."""
    deg_mat = np.diag(np.sum(adj, axis=1))
    laplacian = deg_mat - adj.astype(float)
    eigvals = np.linalg.eigvalsh(laplacian)
    return float(eigvals[1]) if len(eigvals) > 1 else 0.0


def node_betweenness_centrality(adj: np.ndarray) -> List[float]:
    """Brandes' algorithm for unweighted betweenness centrality (normalized)."""
    n = adj.shape[0]
    cb = np.zeros(n, dtype=float)
    for s in range(n):
        stack = []
        pred: List[List[int]] = [[] for _ in range(n)]
        sigma = np.zeros(n, dtype=float)
        sigma[s] = 1.0
        dist = np.full(n, -1, dtype=int)
        dist[s] = 0
        q = [s]
        head = 0
        while head < len(q):
            v = q[head]
            head += 1
            stack.append(v)
            for w in range(n):
                if adj[v, w] == 1:
                    if dist[w] < 0:
                        q.append(w)
                        dist[w] = dist[v] + 1
                    if dist[w] == dist[v] + 1:
                        sigma[w] += sigma[v]
                        pred[w].append(v)
        delta = np.zeros(n, dtype=float)
        while stack:
            w = stack.pop()
            for v in pred[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    norm = (n - 1) * (n - 2)
    return [float(val / norm) if norm > 0 else 0.0 for val in cb]


def full_graph_metrics(adj: np.ndarray, murderer_id: int = 4) -> Dict[str, Any]:
    n = adj.shape[0]
    edges = int(np.sum(adj)) // 2
    dist = shortest_path_matrix(adj)
    diameter = int(np.max(dist))
    avg_path = float(np.sum(dist) / (n * (n - 1)))

    # Fraction of detective-detective pairs reachable within 2 hops (fast triangulation)
    pairs_le_2 = sum(
        1 for i in range(n) for j in range(i + 1, n) if dist[i, j] <= 2
    )
    total_pairs = n * (n - 1) // 2
    two_hop_coverage = float(pairs_le_2 / total_pairs)

    clustering_vals = []
    for i in range(n):
        nbrs = [j for j in range(n) if adj[i, j] == 1]
        k = len(nbrs)
        if k < 2:
            clustering_vals.append(0.0)
        else:
            links = sum(
                1
                for a_idx in range(k)
                for b_idx in range(a_idx + 1, k)
                if adj[nbrs[a_idx], nbrs[b_idx]] == 1
            )
            clustering_vals.append(2.0 * links / (k * (k - 1)))

    degrees = [int(np.sum(adj[i])) for i in range(n)]
    betweenness = node_betweenness_centrality(adj)
    fiedler = algebraic_connectivity(adj)

    # Check if murderer is an articulation point (removing murderer disconnects detectives)
    sub_nodes = [i for i in range(n) if i != murderer_id]
    sub_adj = adj[np.ix_(sub_nodes, sub_nodes)]
    visited = {0}
    q = [0]
    while q:
        u = q.pop(0)
        for v in range(len(sub_nodes)):
            if sub_adj[u, v] == 1 and v not in visited:
                visited.add(v)
                q.append(v)
    murderer_is_cut_vertex = len(visited) < len(sub_nodes)

    return {
        "edges": edges,
        "diameter": diameter,
        "avg_path": avg_path,
        "two_hop_coverage": two_hop_coverage,
        "clustering": float(np.mean(clustering_vals)),
        "fiedler_lambda2": fiedler,
        "murderer_deg": degrees[murderer_id],
        "murderer_betweenness": betweenness[murderer_id],
        "murderer_is_cut_vertex": murderer_is_cut_vertex,
        "max_deg": max(degrees),
        "degrees": degrees,
    }


# ==========================================
# 2. CROSS-SEED AGGREGATION & CONSENSUS GRAPH
# ==========================================
def load_seed_files(paths: List[str]) -> List[Dict[str, Any]]:
    runs = []
    for p in sorted(paths):
        with open(p, "r") as f:
            data = json.load(f)
            data["_source_path"] = p
            runs.append(data)
    return runs


def aggregate_cross_seed(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    seeds = [r["seed"] for r in runs]
    cfg = runs[0].get("config", {})
    murderer_id = cfg.get("eval_murderers", [4])[0]
    min_gens = min(len(r["history"]) for r in runs)

    gens = list(range(0, min_gens + 1))
    best_fit_mat = []
    mean_fit_mat = []
    catch_mat = []
    clue_mat = []
    diam_mat = []

    for r in runs:
        base = r["baseline"]
        base_adj = np.array(base["adj_matrix"], dtype=int)
        b_stats = full_graph_metrics(base_adj, murderer_id=murderer_id)

        b_row = [base["mean_fitness"]]
        m_row = [base["mean_fitness"]]
        c_row = [base["catch_rate"] * 100.0]
        l_row = [base["mean_clue_recall"] * 100.0]
        d_row = [b_stats["diameter"]]

        for g_idx in range(min_gens):
            h = r["history"][g_idx]
            b_row.append(h["overall_best_fit"])
            m_row.append(h["mean_fit"])
            c_row.append(h["mean_catch_rate"] * 100.0)
            l_row.append(float(np.mean([c["mean_clue_recall"] for c in h["population"]])) * 100.0)
            gen_top_adj = np.array(h["population"][0]["adj_matrix"], dtype=int)
            d_row.append(full_graph_metrics(gen_top_adj, murderer_id=murderer_id)["diameter"])

        best_fit_mat.append(b_row)
        mean_fit_mat.append(m_row)
        catch_mat.append(c_row)
        clue_mat.append(l_row)
        diam_mat.append(d_row)

    best_fit_arr = np.array(best_fit_mat, dtype=float)
    mean_fit_arr = np.array(mean_fit_mat, dtype=float)
    catch_arr = np.array(catch_mat, dtype=float)
    clue_arr = np.array(clue_mat, dtype=float)
    diam_arr = np.array(diam_mat, dtype=float)

    # Edge frequency matrix across winning topologies
    n = len(runs[0]["baseline"]["adj_matrix"])
    edge_freq = np.zeros((n, n), dtype=float)
    per_seed_summaries = []

    for r in runs:
        base_adj = np.array(r["baseline"]["adj_matrix"], dtype=int)
        win_adj = np.array(r["overall_best"]["adj_matrix"], dtype=int)
        edge_freq += win_adj.astype(float) / len(runs)

        b_m = full_graph_metrics(base_adj, murderer_id=murderer_id)
        w_m = full_graph_metrics(win_adj, murderer_id=murderer_id)

        added_edges = [
            [i, j] for i in range(n) for j in range(i + 1, n)
            if base_adj[i, j] == 0 and win_adj[i, j] == 1
        ]
        removed_edges = [
            [i, j] for i in range(n) for j in range(i + 1, n)
            if base_adj[i, j] == 1 and win_adj[i, j] == 0
        ]

        per_seed_summaries.append({
            "seed": r["seed"],
            "elapsed_sec": r.get("elapsed_sec"),
            "baseline_fitness": r["baseline"]["mean_fitness"],
            "best_fitness": r["overall_best"]["mean_fitness"],
            "fitness_gain": r["overall_best"]["mean_fitness"] - r["baseline"]["mean_fitness"],
            "baseline_catch_rate": r["baseline"]["catch_rate"],
            "best_catch_rate": r["overall_best"]["catch_rate"],
            "baseline_clue_recall": r["baseline"]["mean_clue_recall"],
            "best_clue_recall": r["overall_best"]["mean_clue_recall"],
            "baseline_metrics": b_m,
            "winner_metrics": w_m,
            "added_edges_vs_baseline": added_edges,
            "removed_edges_vs_baseline": removed_edges,
            "adj_matrix": win_adj.tolist(),
        })

    return {
        "seeds": seeds,
        "num_seeds": len(runs),
        "murderer_id": murderer_id,
        "generations": gens,
        "curves": {
            "overall_best_mean": best_fit_arr.mean(axis=0).tolist(),
            "overall_best_sd": best_fit_arr.std(axis=0).tolist(),
            "pop_mean_mean": mean_fit_arr.mean(axis=0).tolist(),
            "pop_mean_sd": mean_fit_arr.std(axis=0).tolist(),
            "catch_rate_mean": catch_arr.mean(axis=0).tolist(),
            "catch_rate_sd": catch_arr.std(axis=0).tolist(),
            "clue_recall_mean": clue_arr.mean(axis=0).tolist(),
            "clue_recall_sd": clue_arr.std(axis=0).tolist(),
            "diameter_mean": diam_arr.mean(axis=0).tolist(),
            "diameter_sd": diam_arr.std(axis=0).tolist(),
        },
        "edge_frequency_matrix": edge_freq.tolist(),
        "per_seed": per_seed_summaries,
    }


def print_cross_seed_report(agg: Dict[str, Any]) -> None:
    print("=" * 84)
    print(f"CROSS-SEED COMPARATIVE ANALYSIS | Seeds: {agg['seeds']} (N={agg['num_seeds']})")
    print("=" * 84)

    print("\n1. PER-SEED PERFORMANCE & TOPOLOGICAL TRANSFORMATION")
    header = (
        f"{'Seed':<6} | {'Fit (Base->Best)':<18} | {'Catch':<11} | {'Clues':<11} | "
        f"{'E':<5} | {'Diam':<7} | {'AvgPath':<7} | {'Fiedler':<7} | {'P4 Cut?'}"
    )
    print(header)
    print("-" * len(header))

    for s in agg["per_seed"]:
        bm = s["baseline_metrics"]
        wm = s["winner_metrics"]
        fit_str = f"{s['baseline_fitness']:.1f} -> {s['best_fitness']:.1f}"
        catch_str = f"{s['baseline_catch_rate']:.0%}->{s['best_catch_rate']:.0%}"
        clue_str = f"{s['baseline_clue_recall']:.0%}->{s['best_clue_recall']:.0%}"
        e_str = f"{bm['edges']}->{wm['edges']}"
        d_str = f"{bm['diameter']}->{wm['diameter']}"
        ap_str = f"{wm['avg_path']:.2f}"
        f_str = f"{wm['fiedler_lambda2']:.2f}"
        cut_str = f"{bm['murderer_is_cut_vertex']}->{wm['murderer_is_cut_vertex']}"
        print(
            f"{s['seed']:<6} | {fit_str:<18} | {catch_str:<11} | {clue_str:<11} | "
            f"{e_str:<5} | {d_str:<7} | {ap_str:<7} | {f_str:<7} | {cut_str}"
        )

    c = agg["curves"]
    print("\n2. AGGREGATE SUMMARY (GEN 0 vs FINAL GEN, MEAN ± SD ACROSS SEEDS)")
    print(
        f"  Overall Best Fitness : {c['overall_best_mean'][0]:.2f} ± {c['overall_best_sd'][0]:.2f} "
        f"---> {c['overall_best_mean'][-1]:.2f} ± {c['overall_best_sd'][-1]:.2f}"
    )
    print(
        f"  Population Mean Fit  : {c['pop_mean_mean'][0]:.2f} ± {c['pop_mean_sd'][0]:.2f} "
        f"---> {c['pop_mean_mean'][-1]:.2f} ± {c['pop_mean_sd'][-1]:.2f}"
    )
    print(
        f"  Alibi Routing Recall : {c['clue_recall_mean'][0]:.1f}% ± {c['clue_recall_sd'][0]:.1f}% "
        f"---> {c['clue_recall_mean'][-1]:.1f}% ± {c['clue_recall_sd'][-1]:.1f}%"
    )
    print(
        f"  Graph Diameter       : {c['diameter_mean'][0]:.2f} ± {c['diameter_sd'][0]:.2f} "
        f"---> {c['diameter_mean'][-1]:.2f} ± {c['diameter_sd'][-1]:.2f}"
    )

    freq = np.array(agg["edge_frequency_matrix"])
    n = freq.shape[0]
    consensus_edges = [
        (i, j, freq[i, j])
        for i in range(n)
        for j in range(i + 1, n)
        if freq[i, j] >= 0.5
    ]
    consensus_edges.sort(key=lambda x: x[2], reverse=True)
    print("\n3. CONSENSUS EDGES PRESENT IN >= 50% OF EVOLVED WINNERS")
    for i, j, rate in consensus_edges:
        print(f"  Edge (P{i}, P{j}): present in {rate:.0%} of winning topologies")


# ==========================================
# 3. PUBLICATION-READY 4-PANEL CROSS-SEED FIGURE
# ==========================================
def plot_cross_seed_figure(agg: Dict[str, Any], out_png: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(15, 10), dpi=160)
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.25)

    gens = np.array(agg["generations"])
    c = agg["curves"]
    murderer_id = agg["murderer_id"]

    # Panel A: Cross-Seed Fitness Trajectory (Mean ± SD)
    ax1 = fig.add_subplot(gs[0, 0])
    best_m = np.array(c["overall_best_mean"])
    best_s = np.array(c["overall_best_sd"])
    pop_m = np.array(c["pop_mean_mean"])
    pop_s = np.array(c["pop_mean_sd"])

    ax1.plot(gens, best_m, marker="o", lw=2.4, color="#2b6cb0", label="Best-So-Far Fitness (Mean)")
    ax1.fill_between(gens, best_m - best_s, best_m + best_s, color="#2b6cb0", alpha=0.18, label="±1 SD across seeds")
    ax1.plot(gens, pop_m, marker="s", lw=2.0, color="#dd6b20", label="Population Mean Fitness")
    ax1.fill_between(gens, pop_m - pop_s, pop_m + pop_s, color="#dd6b20", alpha=0.15)
    ax1.axhline(best_m[0], color="#718096", ls=":", lw=1.4, label="Snake Baseline")
    ax1.set_title("A. Cross-Seed Evolutionary Fitness (Mean ± SD)", fontweight="bold")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Fitness Score")
    ax1.set_xticks(gens)
    ax1.legend(fontsize=8, loc="lower right")

    # Panel B: Alibi Routing Recall & Diameter Compression
    ax2 = fig.add_subplot(gs[0, 1])
    clue_m = np.array(c["clue_recall_mean"])
    clue_s = np.array(c["clue_recall_sd"])
    diam_m = np.array(c["diameter_mean"])
    diam_s = np.array(c["diameter_sd"])

    l1 = ax2.plot(gens, clue_m, marker="d", lw=2.2, color="#1b9e77", label="Alibi Routing Recall (%)")
    ax2.fill_between(gens, clue_m - clue_s, np.minimum(100.0, clue_m + clue_s), color="#1b9e77", alpha=0.18)
    ax2.set_ylabel("Alibi Routing Recall (%)", color="#1b9e77", fontweight="bold")
    ax2.set_ylim(40, 105)
    ax2.set_xlabel("Generation")
    ax2.set_xticks(gens)

    ax2_twin = ax2.twinx()
    l2 = ax2_twin.plot(gens, diam_m, marker="o", lw=2.2, ls="--", color="#d95f02", label="Graph Diameter (Hops)")
    ax2_twin.fill_between(gens, diam_m - diam_s, diam_m + diam_s, color="#d95f02", alpha=0.14)
    ax2_twin.set_ylabel("Graph Diameter (Hops)", color="#d95f02", fontweight="bold")
    ax2_twin.set_ylim(1.5, 9.0)
    ax2_twin.grid(False)

    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="center right")
    ax2.set_title("B. Diameter Compression Drives Information Routing", fontweight="bold")

    # Panel C: Consensus Topology Overlay (Edge Frequency Across Winning Seeds)
    ax3 = fig.add_subplot(gs[1, 0])
    freq = np.array(agg["edge_frequency_matrix"])
    n = freq.shape[0]
    pos = {i: (i % 3, 2 - (i // 3)) for i in range(n)}

    for i in range(n):
        for j in range(i + 1, n):
            rate = freq[i, j]
            if rate > 0:
                x_vals = [pos[i][0], pos[j][0]]
                y_vals = [pos[i][1], pos[j][1]]
                if rate >= 0.99:
                    color, lw, alpha = "#1b9e77", 3.6, 0.95
                elif rate >= 0.5:
                    color, lw, alpha = "#3182ce", 2.6, 0.80
                else:
                    color, lw, alpha = "#a0aec0", 1.5, 0.45

                dx, dy = abs(x_vals[1] - x_vals[0]), abs(y_vals[1] - y_vals[0])
                if (dx == 2 and dy == 0) or (dx == 0 and dy == 2) or (dx == 2 and dy == 2):
                    ax3.annotate(
                        "",
                        xy=pos[j],
                        xytext=pos[i],
                        arrowprops=dict(
                            arrowstyle="-",
                            color=color,
                            lw=lw,
                            alpha=alpha,
                            connectionstyle="arc3,rad=0.22",
                        ),
                        zorder=1,
                    )
                else:
                    ax3.plot(x_vals, y_vals, color=color, lw=lw, alpha=alpha, zorder=1)

    for i in range(n):
        x, y = pos[i]
        avg_deg = float(np.sum(freq[i]))
        node_color = "#e53e3e" if i == murderer_id else "#2d3748"
        ax3.scatter([x], [y], s=580, color=node_color, edgecolors="black", linewidths=1.8, zorder=3)
        ax3.text(x, y + 0.03, f"P{i}", ha="center", va="center", color="white", fontweight="bold", fontsize=9.5, zorder=4)
        ax3.text(x, y - 0.28, f"k̄={avg_deg:.1f}", ha="center", va="top", color="#2d3748", fontsize=8, zorder=4)

    ax3.set_title("C. Consensus Evolved Backbone (Edge Frequency Across Seeds)", fontweight="bold")
    ax3.set_xlim(-0.55, 2.55)
    ax3.set_ylim(-0.62, 2.55)
    ax3.set_aspect("equal")
    ax3.axis("off")

    # Panel D: Normalized Structural Invariants (Baseline vs Mean Evolved Winner)
    ax4 = fig.add_subplot(gs[1, 1])
    base_m = agg["per_seed"][0]["baseline_metrics"]
    win_metrics = [s["winner_metrics"] for s in agg["per_seed"]]

    metric_keys = ["diameter", "avg_path", "two_hop_coverage", "fiedler_lambda2", "murderer_betweenness"]
    metric_labels = ["Diameter\n(Hops)", "Avg Path\nLength", "2-Hop Pair\nCoverage", "Spectral Gap\n(Fiedler λ₂)", "Murderer P4\nBetweenness"]

    base_vals = [float(base_m[k]) for k in metric_keys]
    win_means = [float(np.mean([wm[k] for wm in win_metrics])) for k in metric_keys]
    win_sds = [float(np.std([wm[k] for wm in win_metrics])) for k in metric_keys]

    x = np.arange(len(metric_keys))
    width = 0.36
    ax4.bar(x - width / 2, base_vals, width, color="#a0aec0", label="Snake Baseline (Gen 0)")
    ax4.bar(x + width / 2, win_means, width, yerr=win_sds, capsize=4, color="#3182ce", label="Evolved Winners (Mean ± SD)")
    ax4.set_xticks(x)
    ax4.set_xticklabels(metric_labels, fontsize=8.5)
    ax4.set_ylabel("Metric Value")
    ax4.set_title("D. Structural Invariants: Elimination of Bottlenecks", fontweight="bold")
    ax4.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        f"Emergent Network Topologies in Multi-Agent Deduction — Cross-Seed Synthesis (Seeds {agg['seeds']})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved cross-seed figure to: {out_png}")


# ==========================================
# 4. OPTIONAL OUT-OF-SAMPLE BENCHMARK (GPU)
# ==========================================
def run_out_of_sample_benchmark(agg: Dict[str, Any], n_random_cases: int = 12) -> Dict[str, Any]:
    """
    Imports run_episode from simulation_par.py and evaluates Baseline vs. all 3 Evolved Winners
    on unseen alibi shuffles, distance-maximized alibis, and all 9 murderer positions.
    """
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from agents import murder_mystery_v16 as sim

    base_adj = np.array(agg["per_seed"][0]["adj_matrix"], dtype=int)
    # Reconstruct baseline from simulation_par to be exact
    base_adj = sim.create_baseline_adj()
    candidates = [("Baseline (Snake)", base_adj)] + [
        (f"Evolved Seed {s['seed']}", np.array(s["adj_matrix"], dtype=int))
        for s in agg["per_seed"]
    ]

    rng = random.Random(2026)
    random_case_seeds = [rng.randint(0, 10**9) for _ in range(n_random_cases)]
    all_murderer_seeds = [rng.randint(0, 10**9) for _ in range(sim.NUM_AGENTS)]

    oos_results: Dict[str, Any] = {}
    print("\n" + "=" * 84)
    print("OUT-OF-SAMPLE GENERALIZATION BENCHMARK (LIVE LLM EVALUATION)")
    print("=" * 84)

    for name, adj in candidates:
        # Suite 1: Unseen random alibi rings (murderer = 4)
        sim.DISTANCE_MAXIMIZED_ALIBIS = False
        rand_eps = [
            sim.run_episode(adj, murderer_id=4, verbose=False, case_seed=cs)
            for cs in random_case_seeds
        ]

        # Suite 2: Hardest distance-maximized alibi rings (murderer = 4)
        sim.DISTANCE_MAXIMIZED_ALIBIS = True
        hard_eps = [
            sim.run_episode(adj, murderer_id=4, verbose=False, case_seed=cs)
            for cs in random_case_seeds[:6]
        ]

        # Suite 3: Generalization across all 9 murderer spawn nodes (0..8)
        sim.DISTANCE_MAXIMIZED_ALIBIS = False
        pos_eps = [
            sim.run_episode(adj, murderer_id=m_id, verbose=False, case_seed=cs)
            for m_id, cs in enumerate(all_murderer_seeds)
        ]

        summary = {
            "unseen_random_fitness": float(np.mean([e["total_fitness"] for e in rand_eps])),
            "unseen_random_catch": float(np.mean([1.0 if e["culprit_found"] else 0.0 for e in rand_eps])),
            "unseen_random_clues": float(np.mean([e["clue_recall_fraction"] for e in rand_eps])),
            "dist_max_fitness": float(np.mean([e["total_fitness"] for e in hard_eps])),
            "dist_max_catch": float(np.mean([1.0 if e["culprit_found"] else 0.0 for e in hard_eps])),
            "dist_max_clues": float(np.mean([e["clue_recall_fraction"] for e in hard_eps])),
            "all_positions_fitness": float(np.mean([e["total_fitness"] for e in pos_eps])),
            "all_positions_catch": float(np.mean([1.0 if e["culprit_found"] else 0.0 for e in pos_eps])),
        }
        oos_results[name] = summary
        print(
            f"{name:<20} | RandFit: {summary['unseen_random_fitness']:5.1f} (Catch {summary['unseen_random_catch']:4.0%}) | "
            f"DistMaxFit: {summary['dist_max_fitness']:5.1f} (Catch {summary['dist_max_catch']:4.0%}) | "
            f"AllNodesFit: {summary['all_positions_fitness']:5.1f} (Catch {summary['all_positions_catch']:4.0%})"
        )

    return oos_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-seed evolutionary network analysis")
    parser.add_argument(
        "json_files",
        nargs="*",
        help="Paths to evo_seed_*.json files (defaults to results/evo_seed_*.json)",
    )
    parser.add_argument(
        "--eval-oos",
        action="store_true",
        help="Run live out-of-sample generalization benchmark (requires active Ollama server)",
    )
    parser.add_argument(
        "--out-dir",
        default="results",
        help="Output directory for cross-seed figure and report JSON",
    )
    args = parser.parse_args()

    files = args.json_files if args.json_files else sorted(glob.glob(os.path.join("results", "evo_seed_*.json")))
    if not files:
        print("No evo_seed_*.json files found. Pass paths explicitly or check results/.")
        sys.exit(1)

    runs = load_seed_files(files)
    agg = aggregate_cross_seed(runs)
    print_cross_seed_report(agg)

    os.makedirs(args.out_dir, exist_ok=True)
    png_path = os.path.join(args.out_dir, "cross_seed_analysis.png")
    plot_cross_seed_figure(agg, png_path)

    if args.eval_oos:
        agg["out_of_sample_benchmark"] = run_out_of_sample_benchmark(agg)

    report_path = os.path.join(args.out_dir, "cross_seed_report.json")
    with open(report_path, "w") as f:
        json.dump(agg, f, indent=2)
    print(f"Saved structured cross-seed report to: {report_path}")