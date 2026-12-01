import sys
import json
import math
import os
from typing import Dict, Any, Optional
import numpy as np
import matplotlib.pyplot as plt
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
        "degrees": degrees,
    }


# ==========================================
# 2. SPATIAL 3x3 TOPOLOGY DRAWING WITH DIFFS
# ==========================================
def draw_edge_segment(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str,
    lw: float,
    ls: str,
    alpha: float,
    zorder: int = 1,
) -> None:
    dx, dy = abs(p2[0] - p1[0]), abs(p2[1] - p1[1])
    is_long_chord = (dx == 2 and dy == 0) or (dx == 0 and dy == 2) or (dx == 2 and dy == 2)
    if is_long_chord:
        ax.annotate(
            "",
            xy=p2,
            xytext=p1,
            arrowprops=dict(
                arrowstyle="-",
                color=color,
                lw=lw,
                ls=ls,
                alpha=alpha,
                connectionstyle="arc3,rad=0.22",
            ),
            zorder=zorder,
        )
    else:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw, ls=ls, alpha=alpha, zorder=zorder)


def draw_generation_panel(
    ax: plt.Axes,
    adj: np.ndarray,
    header_title: str,
    subtitle: str,
    murderer_id: int = 4,
    prev_adj: Optional[np.ndarray] = None,
    is_overall_best: bool = False,
) -> None:
    n = adj.shape[0]
    pos = {i: (i % 3, 2 - (i // 3)) for i in range(n)}
    murderer_nbrs = {j for j in range(n) if adj[murderer_id, j] == 1}

    # 1. Draw removed edges from previous generation as faint dashed red guides
    if prev_adj is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if prev_adj[i, j] == 1 and adj[i, j] == 0:
                    draw_edge_segment(
                        ax, pos[i], pos[j],
                        color="#e53e3e", lw=1.4, ls="--", alpha=0.35, zorder=1
                    )

    # 2. Draw active edges
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] == 1:
                touches_m = i == murderer_id or j == murderer_id
                is_added = prev_adj is not None and prev_adj[i, j] == 0

                if is_added:
                    color, lw, ls, alpha = "#1b9e77", 2.8, "-", 0.95
                elif touches_m:
                    color, lw, ls, alpha = "#d95f02", 2.5, "-", 0.88
                else:
                    color, lw, ls, alpha = "#4a5568", 2.0, "-", 0.70

                draw_edge_segment(ax, pos[i], pos[j], color=color, lw=lw, ls=ls, alpha=alpha, zorder=2)

    # 3. Draw nodes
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
            [x], [y],
            s=520,
            color=node_color,
            edgecolors=edge_color,
            linewidths=1.8,
            zorder=3,
        )
        ax.text(
            x, y + 0.03,
            f"P{i}",
            ha="center", va="center",
            color="white", fontweight="bold", fontsize=9.5,
            zorder=4,
        )
        ax.text(
            x, y - 0.28,
            f"deg={deg}",
            ha="center", va="top",
            color="#2d3748", fontsize=7.5,
            zorder=4,
        )

    title_color = "#1b9e77" if is_overall_best else "#1a202c"
    ax.set_title(
        f"{header_title}\n{subtitle}",
        fontsize=9.2,
        fontweight="bold",
        color=title_color,
        pad=8,
    )
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(-0.62, 2.55)
    ax.set_aspect("equal")
    ax.axis("off")


# ==========================================
# 3. MAIN PROGRESSION GRID BUILDER
# ==========================================
def visualize_progression(json_path: str, out_png: Optional[str] = None, cols: int = 4) -> None:
    with open(json_path, "r") as f:
        data = json.load(f)

    seed = data.get("seed", "unknown")
    cfg = data.get("config", {})
    murderer_id = cfg.get("eval_murderers", [4])[0]
    base = data["baseline"]
    history = data.get("history", [])

    # Collect (gen_label, candidate_dict) starting with Gen 0 Baseline
    snapshots: list[tuple[str, Dict[str, Any]]] = [("Gen 0 (Baseline)", base)]
    for h in history:
        # Population is sorted descending by mean_fitness in simulation_par.py,
        # but sort explicitly here just in case
        pop_sorted = sorted(h["population"], key=lambda x: x["mean_fitness"], reverse=True)
        snapshots.append((f"Gen {h['gen']:02d} Winner", pop_sorted[0]))

    best_overall_fit = max(snap[1]["mean_fitness"] for snap in snapshots)
    base_fit = base["mean_fitness"]

    total_panels = len(snapshots)
    n_cols = min(cols, total_panels)
    n_rows = math.ceil(total_panels / n_cols)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.2 * n_cols, 4.3 * n_rows),
        dpi=150,
    )
    axes_flat = np.array(axes).reshape(-1) if total_panels > 1 else [axes]

    prev_adj: Optional[np.ndarray] = None
    for idx, (label, cand) in enumerate(snapshots):
        ax = axes_flat[idx]
        adj = np.array(cand["adj_matrix"], dtype=int)
        stats = graph_stats(adj, murderer_id=murderer_id)

        fit = cand["mean_fitness"]
        catch = cand.get("catch_rate", 0.0)
        clues = cand.get("mean_clue_recall", 0.0)
        is_top = math.isclose(fit, best_overall_fit, rel_tol=1e-6) and idx > 0

        star = " ★" if is_top else ""
        delta_str = "" if idx == 0 else f" ({fit - base_fit:+.1f})"
        header = f"{label}{star} | Fit: {fit:.1f}{delta_str}"
        subtitle = (
            f"Catch: {catch:.0%} | Clues: {clues:.0%}\n"
            f"E={stats['edges']} | Diam={stats['diameter']} | Clust={stats['clustering']:.2f}"
        )

        draw_generation_panel(
            ax,
            adj,
            header_title=header,
            subtitle=subtitle,
            murderer_id=murderer_id,
            prev_adj=prev_adj,
            is_overall_best=is_top,
        )
        prev_adj = adj

    # Hide unused grid slots
    for idx in range(total_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e53e3e", markersize=9, label=f"Murderer (P{murderer_id})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ed8936", markersize=9, label="Watchdog Neighbor"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3182ce", markersize=9, label="Outer Detective"),
        Line2D([0], [0], color="#1b9e77", lw=2.6, label="Added vs. Prev Gen"),
        Line2D([0], [0], color="#e53e3e", lw=1.5, ls="--", alpha=0.5, label="Removed vs. Prev Gen"),
        Line2D([0], [0], color="#d95f02", lw=2.4, label="Murderer Link"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.01),
        ncol=3,
        fontsize=8.5,
        frameon=True,
    )

    fig.suptitle(
        f"Evolutionary Topology Progression — Seed {seed} | Model: {cfg.get('model_name')} | "
        f"Edge Budget: [{cfg.get('min_edge')}, {cfg.get('edge_budget')}]",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )

    plt.tight_layout(rect=[0, 0.07, 1, 0.95])

    if out_png is None:
        stem, _ = os.path.splitext(json_path)
        out_png = f"{stem}_progression.png"

    plt.savefig(out_png, bbox_inches="tight")
    print(f"Saved generation progression grid ({total_panels} networks) to: {out_png}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python visualize_progression.py results/evo_seed_64.json [optional_output.png]")
        sys.exit(1)
    json_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) > 2 else None
    visualize_progression(json_file, output_file)