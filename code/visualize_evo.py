import sys
import json
import os
from collections import Counter
from typing import Dict, List, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D


# ==========================================
# 1. GRAPH METRICS (PURE NUMPY)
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


def graph_stats(adj: np.ndarray, murderer_id: int = 4) -> Dict[str, Any]:
    n = adj.shape[0]
    edges = int(np.sum(adj)) // 2
    dist = shortest_path_matrix(adj)
    diameter = int(np.max(dist))
    avg_path = float(np.sum(dist) / (n * (n - 1)))

    # Local clustering coefficient averaged across nodes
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
    return {
        "edges": edges,
        "diameter": diameter,
        "avg_path": avg_path,
        "clustering": float(np.mean(clustering_vals)),
        "murderer_deg": degrees[murderer_id],
        "max_deg": max(degrees),
        "degrees": degrees,
    }


# ==========================================
# 2. SPATIAL 3x3 TOPOLOGY DRAWING
# ==========================================
def draw_topology(
    ax: plt.Axes,
    adj: np.ndarray,
    title: str,
    murderer_id: int = 4,
    baseline_adj: np.ndarray | None = None,
) -> None:
    n = adj.shape[0]
    # 3x3 spatial coordinates matching node IDs 0..8
    pos = {i: (i % 3, 2 - (i // 3)) for i in range(n)}
    murderer_nbrs = {j for j in range(n) if adj[murderer_id, j] == 1}

    # Draw edges
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] == 1:
                x_vals = [pos[i][0], pos[j][0]]
                y_vals = [pos[i][1], pos[j][1]]
                touches_m = i == murderer_id or j == murderer_id
                is_new = baseline_adj is not None and baseline_adj[i, j] == 0

                if touches_m:
                    color, lw, ls, alpha = "#d95f02", 2.6, "-", 0.90
                elif is_new:
                    color, lw, ls, alpha = "#1b9e77", 2.4, "-", 0.90
                else:
                    color, lw, ls, alpha = "#4a5568", 2.0, "-", 0.70

                # Slight curve on long chord edges so overlapping 3x3 collinear links stay visible
                dx, dy = abs(x_vals[1] - x_vals[0]), abs(y_vals[1] - y_vals[0])
                if (dx == 2 and dy == 0) or (dx == 0 and dy == 2) or (dx == 2 and dy == 2):
                    ax.annotate(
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
                    ax.plot(x_vals, y_vals, color=color, lw=lw, ls=ls, alpha=alpha, zorder=1)

    # Draw nodes
    for i in range(n):
        x, y = pos[i]
        deg = int(np.sum(adj[i]))
        if i == murderer_id:
            node_color, edge_color = "#e53e3e", "#742a2a"
        elif i in murderer_nbrs:
            node_color, edge_color = "#ed8936", "#7b341e"
        else:
            node_color, edge_color = "#3182ce", "#1a365d"

        ax.scatter(
            [x],
            [y],
            s=620,
            color=node_color,
            edgecolors=edge_color,
            linewidths=2.0,
            zorder=3,
        )
        ax.text(
            x,
            y + 0.03,
            f"P{i}",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
            fontsize=10,
            zorder=4,
        )
        ax.text(
            x,
            y - 0.27,
            f"deg={deg}",
            ha="center",
            va="top",
            color="#2d3748",
            fontsize=8,
            zorder=4,
        )

    stats = graph_stats(adj, murderer_id=murderer_id)
    ax.set_title(
        f"{title}\nE={stats['edges']} | Diam={stats['diameter']} | "
        f"AvgPath={stats['avg_path']:.2f} | Clust={stats['clustering']:.2f}",
        fontsize=10,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.6, 2.55)
    ax.set_aspect("equal")
    ax.axis("off")


# ==========================================
# 3. TERMINAL SUMMARY & TRANSCRIPT DIGEST
# ==========================================
def print_console_report(data: Dict[str, Any]) -> None:
    seed = data.get("seed")
    cfg = data.get("config", {})
    env = data.get("runtime_env", {})
    base = data["baseline"]
    best = data["overall_best"]
    murderer_id = cfg.get("eval_murderers", [4])[0]

    print("=" * 72)
    print(f"EVOLUTIONARY SUMMARY REPORT | Seed {seed} | Model: {cfg.get('model_name')}")
    print(
        f"Job ID: {env.get('slurm_job_id')} | Elapsed: {data.get('elapsed_sec')}s | "
        f"Completed Gen: {data.get('completed_gen')}/{cfg.get('generations')}"
    )
    print(
        f"Baseline: {cfg.get('baseline_topology')} | Edge Budget: [{cfg.get('min_edge')}, "
        f"{cfg.get('edge_budget')}] | DistMax Alibis: {cfg.get('distance_maximized_alibis')}"
    )
    print("=" * 72)

    b_stats = graph_stats(np.array(base["adj_matrix"]), murderer_id=murderer_id)
    w_stats = graph_stats(np.array(best["adj_matrix"]), murderer_id=murderer_id)

    print(
        f"\n[BASELINE] Fitness: {base['mean_fitness']:6.2f} | Catch: {base['catch_rate']:4.0%} | "
        f"VoteShare: {base['mean_vote_share']:4.0%} | ClueRecall: {base['mean_clue_recall']:4.0%} | "
        f"E={b_stats['edges']}, Diam={b_stats['diameter']}, Clust={b_stats['clustering']:.2f}"
    )
    print(
        f"[BEST EVO] Fitness: {best['mean_fitness']:6.2f} | Catch: {best['catch_rate']:4.0%} | "
        f"VoteShare: {best['mean_vote_share']:4.0%} | ClueRecall: {best['mean_clue_recall']:4.0%} | "
        f"E={w_stats['edges']}, Diam={w_stats['diameter']}, Clust={w_stats['clustering']:.2f}"
    )
    print(f"[GAIN]     Delta Fitness: {best['mean_fitness'] - base['mean_fitness']:+.2f}")

    lineage = best.get("lineage", {})
    print(f"\nWinner Origin: {lineage}")

    print("\nGeneration Progression:")
    for h in data.get("history", []):
        print(
            f"  Gen {h['gen']:02d} ({h['duration_sec']:6.1f}s) | "
            f"GenBest: {h['best_fit']:6.2f} | PopMean: {h['mean_fit']:6.2f} | "
            f"CatchRate: {h['mean_catch_rate']:4.0%} | OverallBest: {h['overall_best_fit']:6.2f}"
        )

    replay = data.get("winner_replay")
    if replay:
        print("\n" + "-" * 72)
        print(
            f"WINNER REPLAY DIGEST (Murderer: P{replay['murderer_id']} | "
            f"Framed: P{replay['framed_suspect']} | Fake Witness: P{replay['fake_alibi_pair'][0]})"
        )
        print(f"True Alibi Chain: {replay['true_alibi_chain']}")
        for rnd in replay.get("round_transcripts", []):
            r_num = rnd["round"]
            votes_str = ", ".join(
                f"P{a['agent_id']}->P{a['accuse']}({len(a['detected_contradictions'])}c)"
                for a in rnd["agents"]
                if a["role"] != "murderer"
            )
            print(f"  Round {r_num}: {votes_str}")
        print(
            f"Final Verdict: TopPick=P{replay['top_suspect']} | "
            f"CulpritFound={replay['culprit_found']} | Fitness={replay['total_fitness']:.2f}"
        )
        print("-" * 72)


# ==========================================
# 4. MULTI-PANEL FIGURE GENERATOR
# ==========================================
def visualize_run(json_path: str, out_png: str | None = None) -> None:
    with open(json_path, "r") as f:
        data = json.load(f)

    print_console_report(data)

    seed = data.get("seed", "unknown")
    cfg = data.get("config", {})
    murderer_id = cfg.get("eval_murderers", [4])[0]
    base = data["baseline"]
    best = data["overall_best"]
    history = data.get("history", [])

    base_adj = np.array(base["adj_matrix"], dtype=int)
    best_adj = np.array(best["adj_matrix"], dtype=int)

    gens = [0] + [h["gen"] for h in history]
    best_fits = [base["mean_fitness"]] + [h["best_fit"] for h in history]
    mean_fits = [base["mean_fitness"]] + [h["mean_fit"] for h in history]
    overall_fits = [base["mean_fitness"]] + [h["overall_best_fit"] for h in history]

    catch_rates = [base["catch_rate"] * 100.0] + [h["mean_catch_rate"] * 100.0 for h in history]
    vote_shares = [base["mean_vote_share"] * 100.0] + [
        float(np.mean([c["mean_vote_share"] for c in h["population"]])) * 100.0
        for h in history
    ]
    clue_recalls = [base["mean_clue_recall"] * 100.0] + [
        float(np.mean([c["mean_clue_recall"] for c in h["population"]])) * 100.0
        for h in history
    ]

    # Structural trajectories of the generation-best networks
    best_nets = [base_adj] + [np.array(h["population"][0]["adj_matrix"], dtype=int) for h in history]
    gen_stats = [graph_stats(net, murderer_id=murderer_id) for net in best_nets]
    diameters = [s["diameter"] for s in gen_stats]
    avg_paths = [s["avg_path"] for s in gen_stats]
    edge_counts = [s["edges"] for s in gen_stats]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig = plt.figure(figsize=(16, 10), dpi=150)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.28)

    # Panel A: Fitness Evolution
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(gens, overall_fits, marker="o", lw=2.4, color="#2b6cb0", label="Overall Best Fitness")
    ax1.plot(gens, best_fits, marker="s", lw=1.6, ls="--", color="#38a169", label="Gen Best Fitness")
    ax1.plot(gens, mean_fits, marker="^", lw=1.6, color="#dd6b20", label="Population Mean")
    ax1.axhline(base["mean_fitness"], color="#718096", ls=":", lw=1.4, label="Baseline")
    ax1.set_title("A. Evolutionary Fitness Trajectory", fontweight="bold")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Mean Fitness Score")
    ax1.set_xticks(gens)
    ax1.legend(fontsize=8, loc="best")

    # Panel B: Detective Consensus & Alibi Routing (%)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(gens, catch_rates, marker="o", lw=2.2, color="#e53e3e", label="Catch Rate (%)")
    ax2.plot(gens, vote_shares, marker="s", lw=2.0, color="#805ad5", label="Murderer Vote Share (%)")
    ax2.plot(gens, clue_recalls, marker="d", lw=2.0, color="#319795", label="Alibi Recall (%)")
    ax2.set_title("B. Detective Consensus & Alibi Routing", fontweight="bold")
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_ylim(-5, 105)
    ax2.set_xticks(gens)
    ax2.legend(fontsize=8, loc="best")

    # Panel C: Topological Compression (Diameter, Avg Path, Edge Count)
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.plot(gens, diameters, marker="o", lw=2.2, color="#d69e2e", label="Graph Diameter")
    ax3.plot(gens, avg_paths, marker="s", lw=2.0, color="#3182ce", label="Avg Shortest Path")
    ax3.plot(gens, edge_counts, marker="^", lw=1.8, ls="--", color="#4a5568", label="Edge Count (E)")
    ax3.set_title("C. Topological Compression (Gen Best)", fontweight="bold")
    ax3.set_xlabel("Generation")
    ax3.set_ylabel("Hops / Edges")
    ax3.set_xticks(gens)
    ax3.legend(fontsize=8, loc="best")

    # Panel D: Baseline Topology
    ax4 = fig.add_subplot(gs[1, 0])
    draw_topology(
        ax4,
        base_adj,
        f"D. Baseline ({cfg.get('baseline_topology', 'snake')})",
        murderer_id=murderer_id,
    )

    # Panel E: Best Evolved Topology
    ax5 = fig.add_subplot(gs[1, 1])
    draw_topology(
        ax5,
        best_adj,
        "E. Best Evolved Network",
        murderer_id=murderer_id,
        baseline_adj=base_adj,
    )
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e53e3e", markersize=9, label=f"Murderer (P{murderer_id})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ed8936", markersize=9, label="Watchdog Neighbor"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3182ce", markersize=9, label="Outer Detective"),
        Line2D([0], [0], color="#1b9e77", lw=2.2, label="Evolved Shortcut"),
    ]
    ax5.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.5, frameon=True)

    # Panel F: Detective Accusation Distribution (Baseline vs Best)
    ax6 = fig.add_subplot(gs[1, 2])
    base_votes = [v for ep in base.get("episodes", []) for v in ep.get("detective_votes", [])]
    best_votes = [v for ep in best.get("episodes", []) for v in ep.get("detective_votes", [])]
    base_counts = Counter(base_votes)
    best_counts = Counter(best_votes)

    players = list(range(cfg.get("num_agents", 9)))
    x = np.arange(len(players))
    width = 0.38
    ax6.bar(x - width / 2, [base_counts.get(p, 0) for p in players], width, color="#a0aec0", label="Baseline Votes")
    ax6.bar(x + width / 2, [best_counts.get(p, 0) for p in players], width, color="#3182ce", label="Best Evolved Votes")
    ax6.axvline(murderer_id, color="#e53e3e", ls="--", lw=1.5, label=f"True Murderer (P{murderer_id})")
    ax6.set_title("F. Detective Accusation Distribution", fontweight="bold")
    ax6.set_xlabel("Accused Player ID")
    ax6.set_ylabel("Total Votes Across 3 Episodes")
    ax6.set_xticks(x)
    ax6.set_xticklabels([f"P{p}" for p in players])
    ax6.legend(fontsize=8, loc="best")

    fig.suptitle(
        f"Network Topology Evolution — Seed {seed} | Model: {cfg.get('model_name')} | "
        f"Fitness: {base['mean_fitness']:.1f} → {best['mean_fitness']:.1f} "
        f"({best['mean_fitness'] - base['mean_fitness']:+.1f})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    if out_png is None:
        stem, _ = os.path.splitext(json_path)
        out_png = f"{stem}_summary.png"

    plt.savefig(out_png, bbox_inches="tight")
    print(f"\nSaved visualization to: {out_png}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_evo.py results/evo_seed_64.json [optional_output.png]")
        sys.exit(1)
    json_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    visualize_run(json_file, output_file)