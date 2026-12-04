import os
import re
import sys
import json
import glob
import argparse
from collections import Counter
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESULTS_DIR = os.path.join(PROJECT_ROOT, "finalized_evolutions")


# ==========================================
# 1. GRAPH METRICS & VOTING/CLUE EXTRACTION (PURE NUMPY)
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
        "max_deg": max(degrees),
        "degrees": degrees,
    }


def extract_candidate_voting_and_clues(
    cand: Dict[str, Any],
    n_agents: int = 9,
    murderer_id: int = 4,
) -> Dict[str, Any]:
    """
    Extracts per-detective catch rates, voting precision, conviction margin,
    wrongful accusation counts, and clue recall metrics from a candidate dict.
    """
    detectives = [i for i in range(n_agents) if i != murderer_id]
    episodes = cand.get("episodes", [])

    per_det_hits: Dict[int, List[float]] = {d: [] for d in detectives}
    per_det_targets: Dict[int, Counter] = {d: Counter() for d in detectives}
    per_agent_clue_vals: Dict[int, List[float]] = {i: [] for i in range(n_agents)}

    all_votes: List[int] = []
    wrongful_votes: Counter = Counter()
    margins: List[float] = []
    ep_catches: List[float] = []
    ep_clues: List[float] = []

    for ep in episodes:
        raw_votes = ep.get("detective_votes", [])
        vote_map: Dict[int, int] = {}

        if isinstance(raw_votes, dict):
            for k, v in raw_votes.items():
                det_id = int(k)
                if det_id != murderer_id:
                    vote_map[det_id] = int(v)
        elif isinstance(raw_votes, list) and len(raw_votes) > 0:
            if isinstance(raw_votes[0], dict):
                for item in raw_votes:
                    det_id = int(item.get("agent_id", item.get("voter", -1)))
                    target_id = int(item.get("accuse", item.get("target", -1)))
                    if det_id in per_det_hits and target_id >= 0:
                        vote_map[det_id] = target_id
            else:
                for det_id, target_id in zip(detectives, raw_votes):
                    vote_map[det_id] = int(target_id)

        ep_vote_counts = Counter(vote_map.values())
        for det_id in detectives:
            if det_id in vote_map:
                target = vote_map[det_id]
                all_votes.append(target)
                per_det_targets[det_id][target] += 1
                per_det_hits[det_id].append(1.0 if target == murderer_id else 0.0)
                if target != murderer_id:
                    wrongful_votes[target] += 1

        # Conviction margin: (votes for murderer - top innocent votes) / num_detectives
        if len(detectives) > 0 and vote_map:
            m_votes = ep_vote_counts.get(murderer_id, 0)
            innocent_votes = [
                cnt for pid, cnt in ep_vote_counts.items() if pid != murderer_id
            ]
            top_innocent = max(innocent_votes) if innocent_votes else 0
            margins.append((m_votes - top_innocent) / len(detectives))

        if "culprit_found" in ep:
            ep_catches.append(1.0 if ep["culprit_found"] else 0.0)
        elif ep_vote_counts:
            top_pid = ep_vote_counts.most_common(1)[0][0]
            ep_catches.append(1.0 if top_pid == murderer_id else 0.0)

        if "clue_recall_fraction" in ep:
            ep_clues.append(float(ep["clue_recall_fraction"]))

        # Optional per-agent clue recall if serialized in episode dict
        agent_clues = ep.get("agent_clue_recall") or ep.get("per_agent_clue_recall")
        if isinstance(agent_clues, dict):
            for k, val in agent_clues.items():
                pid = int(k)
                if 0 <= pid < n_agents:
                    per_agent_clue_vals[pid].append(float(val))
        elif isinstance(agent_clues, list) and len(agent_clues) == n_agents:
            for pid, val in enumerate(agent_clues):
                per_agent_clue_vals[pid].append(float(val))

    per_agent_catch_rate: Dict[int, Optional[float]] = {}
    per_agent_top_suspect: Dict[int, Optional[int]] = {}
    for i in range(n_agents):
        if i == murderer_id:
            per_agent_catch_rate[i] = None
            per_agent_top_suspect[i] = None
        else:
            hits = per_det_hits[i]
            per_agent_catch_rate[i] = (
                float(np.mean(hits)) if hits else float(cand.get("mean_vote_share", 0.0))
            )
            per_agent_top_suspect[i] = (
                per_det_targets[i].most_common(1)[0][0] if per_det_targets[i] else None
            )

    voting_precision = (
        float(sum(1 for v in all_votes if v == murderer_id) / len(all_votes))
        if all_votes
        else float(cand.get("mean_vote_share", 0.0))
    )
    catch_rate = (
        float(np.mean(ep_catches))
        if ep_catches
        else float(cand.get("catch_rate", 0.0))
    )
    clue_recall = (
        float(np.mean(ep_clues))
        if ep_clues
        else float(cand.get("mean_clue_recall", 0.0))
    )
    conviction_margin = float(np.mean(margins)) if margins else 0.0

    per_agent_clue_recall: Dict[int, Optional[float]] = {}
    for i in range(n_agents):
        vals = per_agent_clue_vals[i]
        per_agent_clue_recall[i] = float(np.mean(vals)) if vals else None

    return {
        "mean_fitness": float(cand.get("mean_fitness", 0.0)),
        "catch_rate": catch_rate,
        "voting_precision": voting_precision,
        "clue_recall": clue_recall,
        "conviction_margin": conviction_margin,
        "per_agent_catch_rate": per_agent_catch_rate,
        "per_agent_top_suspect": per_agent_top_suspect,
        "per_agent_clue_recall": per_agent_clue_recall,
        "all_votes": all_votes,
        "wrongful_vote_counts": {int(k): int(v) for k, v in wrongful_votes.items()},
    }


# ==========================================
# 2. CROSS-SEED AGGREGATION & SATURATION-CONVICTION ANALYTICS
# ==========================================
def _natural_seed_key(path: str) -> Tuple[int, str]:
    base = os.path.basename(path)
    nums = re.findall(r"\d+", base)
    return (int(nums[0]) if nums else 0, base)


def load_seed_files(paths: List[str]) -> List[Dict[str, Any]]:
    runs = []
    for p in sorted(paths, key=_natural_seed_key):
        with open(p, "r") as f:
            data = json.load(f)
            data["_source_path"] = p
            runs.append(data)
    runs.sort(key=lambda r: int(r.get("seed", 0)))
    return runs


def analyze_topologies_and_voting(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    seeds = [r["seed"] for r in runs]
    cfg = runs[0].get("config", {})
    n_agents = int(cfg.get("num_agents", len(runs[0]["baseline"]["adj_matrix"])))
    murderer_id = int(cfg.get("eval_murderers", [4])[0])
    min_gens = min(len(r.get("history", [])) for r in runs)
    gens = list(range(0, min_gens + 1))

    # Matrices of shape (num_seeds, n_agents, min_gens + 1)
    det_catch_cube = np.full((len(runs), n_agents, min_gens + 1), np.nan, dtype=float)

    clue_mat = []
    prec_mat = []
    catch_mat = []
    margin_mat = []
    clust_mat = []
    diam_mat = []

    scatter_points: List[Dict[str, float]] = []

    base_vote_hist = Counter()
    win_vote_hist = Counter()
    per_seed_summaries: List[Dict[str, Any]] = []

    for s_idx, r in enumerate(runs):
        base = r["baseline"]
        win = r["overall_best"]
        base_adj = np.array(base["adj_matrix"], dtype=int)
        win_adj = np.array(win["adj_matrix"], dtype=int)

        b_stats = graph_stats(base_adj, murderer_id=murderer_id)
        w_stats = graph_stats(win_adj, murderer_id=murderer_id)

        b_vc = extract_candidate_voting_and_clues(base, n_agents=n_agents, murderer_id=murderer_id)
        w_vc = extract_candidate_voting_and_clues(win, n_agents=n_agents, murderer_id=murderer_id)

        base_vote_hist.update(b_vc["all_votes"])
        win_vote_hist.update(w_vc["all_votes"])

        # Gen 0 row
        clue_row = [b_vc["clue_recall"] * 100.0]
        prec_row = [b_vc["voting_precision"] * 100.0]
        catch_row = [b_vc["catch_rate"] * 100.0]
        margin_row = [b_vc["conviction_margin"] * 100.0]
        clust_row = [b_stats["clustering"]]
        diam_row = [float(b_stats["diameter"])]

        for pid in range(n_agents):
            val = b_vc["per_agent_catch_rate"][pid]
            if val is not None:
                det_catch_cube[s_idx, pid, 0] = val * 100.0

        # Generations 1..min_gens
        for g_idx in range(min_gens):
            h = r["history"][g_idx]
            pop_sorted = sorted(h["population"], key=lambda x: x["mean_fitness"], reverse=True)
            top_cand = pop_sorted[0]
            top_adj = np.array(top_cand["adj_matrix"], dtype=int)
            top_stats = graph_stats(top_adj, murderer_id=murderer_id)
            top_vc = extract_candidate_voting_and_clues(top_cand, n_agents=n_agents, murderer_id=murderer_id)

            clue_row.append(top_vc["clue_recall"] * 100.0)
            prec_row.append(top_vc["voting_precision"] * 100.0)
            catch_row.append(top_vc["catch_rate"] * 100.0)
            margin_row.append(top_vc["conviction_margin"] * 100.0)
            clust_row.append(top_stats["clustering"])
            diam_row.append(float(top_stats["diameter"]))

            for pid in range(n_agents):
                val = top_vc["per_agent_catch_rate"][pid]
                if val is not None:
                    det_catch_cube[s_idx, pid, g_idx + 1] = val * 100.0

            for cand in pop_sorted:
                c_adj = np.array(cand["adj_matrix"], dtype=int)
                c_st = graph_stats(c_adj, murderer_id=murderer_id)
                scatter_points.append({
                    "seed": int(r["seed"]),
                    "gen": int(h["gen"]),
                    "clustering": float(c_st["clustering"]),
                    "diameter": float(c_st["diameter"]),
                    "edges": float(c_st["edges"]),
                    "clue_recall": float(cand.get("mean_clue_recall", 0.0)) * 100.0,
                    "voting_precision": float(cand.get("mean_vote_share", 0.0)) * 100.0,
                    "catch_rate": float(cand.get("catch_rate", 0.0)) * 100.0,
                    "mean_fitness": float(cand.get("mean_fitness", 0.0)),
                })

        clue_mat.append(clue_row)
        prec_mat.append(prec_row)
        catch_mat.append(catch_row)
        margin_mat.append(margin_row)
        clust_mat.append(clust_row)
        diam_mat.append(diam_row)

        per_seed_summaries.append({
            "seed": r["seed"],
            "model_name": cfg.get("model_name"),
            "baseline_adj": base_adj.tolist(),
            "winner_adj": win_adj.tolist(),
            "baseline_stats": b_stats,
            "winner_stats": w_stats,
            "baseline_voting": {
                k: v for k, v in b_vc.items() if k != "all_votes"
            },
            "winner_voting": {
                k: v for k, v in w_vc.items() if k != "all_votes"
            },
            "detective_catch_progression": det_catch_cube[s_idx].tolist(),
        })

    clue_arr = np.array(clue_mat, dtype=float)
    prec_arr = np.array(prec_mat, dtype=float)
    catch_arr = np.array(catch_mat, dtype=float)
    margin_arr = np.array(margin_mat, dtype=float)
    clust_arr = np.array(clust_mat, dtype=float)
    diam_arr = np.array(diam_mat, dtype=float)

    det_catch_mean = np.full((n_agents, min_gens + 1), np.nan, dtype=float)
    det_catch_sd = np.full((n_agents, min_gens + 1), np.nan, dtype=float)
    for pid in range(n_agents):
        if pid != murderer_id:
            det_catch_mean[pid] = np.nanmean(det_catch_cube[:, pid, :], axis=0)
            det_catch_sd[pid] = np.nanstd(det_catch_cube[:, pid, :], axis=0)

    return {
        "seeds": seeds,
        "num_seeds": len(runs),
        "n_agents": n_agents,
        "murderer_id": murderer_id,
        "baseline_topology": cfg.get("baseline_topology", "snake"),
        "generations": gens,
        "curves": {
            "clue_recall_mean": clue_arr.mean(axis=0).tolist(),
            "clue_recall_sd": clue_arr.std(axis=0).tolist(),
            "voting_precision_mean": prec_arr.mean(axis=0).tolist(),
            "voting_precision_sd": prec_arr.std(axis=0).tolist(),
            "catch_rate_mean": catch_arr.mean(axis=0).tolist(),
            "catch_rate_sd": catch_arr.std(axis=0).tolist(),
            "conviction_margin_mean": margin_arr.mean(axis=0).tolist(),
            "conviction_margin_sd": margin_arr.std(axis=0).tolist(),
            "clustering_mean": clust_arr.mean(axis=0).tolist(),
            "clustering_sd": clust_arr.std(axis=0).tolist(),
            "diameter_mean": diam_arr.mean(axis=0).tolist(),
            "diameter_sd": diam_arr.std(axis=0).tolist(),
        },
        "detective_catch_heatmap": {
            "mean_pct": det_catch_mean.tolist(),
            "sd_pct": det_catch_sd.tolist(),
        },
        "aggregate_vote_distribution": {
            "baseline": {int(p): int(base_vote_hist.get(p, 0)) for p in range(n_agents)},
            "winners": {int(p): int(win_vote_hist.get(p, 0)) for p in range(n_agents)},
        },
        "candidate_tradeoff_points": scatter_points,
        "per_seed": per_seed_summaries,
    }


# ==========================================
# 3. SPATIAL 3x3 TOPOLOGY & VOTING OVERLAY DRAWING
# ==========================================
def draw_edge_segment(
    ax: plt.Axes,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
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


def draw_topology_with_voting(
    ax: plt.Axes,
    adj: np.ndarray,
    title: str,
    voting_info: Dict[str, Any],
    murderer_id: int = 4,
    baseline_adj: Optional[np.ndarray] = None,
    is_winner: bool = False,
) -> None:
    """
    Draws the 3x3 spatial network matching visualize_evo.py and visualize_evo_progression.py,
    annotated with each detective's voting precision (and clue recall if available).
    """
    n = adj.shape[0]
    pos = {i: (i % 3, 2 - (i // 3)) for i in range(n)}
    murderer_nbrs = {j for j in range(n) if adj[murderer_id, j] == 1}

    # Faint dashed red guides for removed baseline edges
    if baseline_adj is not None:
        for i in range(n):
            for j in range(i + 1, n):
                if baseline_adj[i, j] == 1 and adj[i, j] == 0:
                    draw_edge_segment(
                        ax, pos[i], pos[j],
                        color="#e53e3e", lw=1.3, ls="--", alpha=0.30, zorder=1
                    )

    # Active edges
    for i in range(n):
        for j in range(i + 1, n):
            if adj[i, j] == 1:
                touches_m = i == murderer_id or j == murderer_id
                is_new = baseline_adj is not None and baseline_adj[i, j] == 0

                if is_new:
                    color, lw, ls, alpha = "#1b9e77", 2.6, "-", 0.92
                elif touches_m:
                    color, lw, ls, alpha = "#d95f02", 2.5, "-", 0.88
                else:
                    color, lw, ls, alpha = "#4a5568", 2.0, "-", 0.70

                draw_edge_segment(ax, pos[i], pos[j], color=color, lw=lw, ls=ls, alpha=alpha, zorder=2)

    # Nodes with degree + detective voting precision badges
    per_acc = voting_info.get("per_agent_catch_rate", {})
    per_rec = voting_info.get("per_agent_clue_recall", {})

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
            s=560,
            color=node_color,
            edgecolors=edge_color,
            linewidths=1.9,
            zorder=3,
        )
        ax.text(
            x, y + 0.03,
            f"P{i}",
            ha="center", va="center",
            color="white", fontweight="bold", fontsize=9.5,
            zorder=4,
        )

        if i == murderer_id:
            sub_lbl = f"k={deg} | culprit"
        else:
            acc = per_acc.get(i)
            rec = per_rec.get(i)
            acc_str = f"{acc:.0%}" if acc is not None else "n/a"
            if rec is not None:
                sub_lbl = f"k={deg} | v={acc_str} | r={rec:.0%}"
            else:
                sub_lbl = f"k={deg} | v={acc_str}"

        ax.text(
            x, y - 0.27,
            sub_lbl,
            ha="center", va="top",
            color="#2d3748", fontsize=7.5,
            zorder=4,
        )

    stats = graph_stats(adj, murderer_id=murderer_id)
    catch = voting_info.get("catch_rate", 0.0)
    prec = voting_info.get("voting_precision", 0.0)
    clues = voting_info.get("clue_recall", 0.0)
    title_color = "#1b9e77" if is_winner else "#1a202c"

    ax.set_title(
        f"{title}\n"
        f"E={stats['edges']} | Diam={stats['diameter']} | Clust={stats['clustering']:.2f}\n"
        f"Catch={catch:.0%} | Prec={prec:.0%} | Clues={clues:.0%}",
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
# 4. PUBLICATION-READY MULTI-PANEL FIGURES
# ==========================================
def plot_topologies_and_voting_figure(summary: Dict[str, Any], out_png: str) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    per_seed = summary["per_seed"]
    n_seeds = len(per_seed)
    n_agents = summary["n_agents"]
    murderer_id = summary["murderer_id"]
    gens = np.array(summary["generations"])
    c = summary["curves"]

    top_cols = 1 + n_seeds
    fig_width = max(15.5, 4.2 * top_cols)
    fig = plt.figure(figsize=(fig_width, 10.6), dpi=160)
    outer_gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.05, 1.05], hspace=0.38
    )

    # ------------------------------------------
    # TOP ROW: Baseline + Seed Winning Topologies (3x3 Spatial Grid)
    # ------------------------------------------
    top_gs = gridspec.GridSpecFromSubplotSpec(
        1, top_cols, subplot_spec=outer_gs[0], wspace=0.22
    )

    base_adj = np.array(per_seed[0]["baseline_adj"], dtype=int)
    base_avg_voting = {
        "catch_rate": float(np.mean([s["baseline_voting"]["catch_rate"] for s in per_seed])),
        "voting_precision": float(np.mean([s["baseline_voting"]["voting_precision"] for s in per_seed])),
        "clue_recall": float(np.mean([s["baseline_voting"]["clue_recall"] for s in per_seed])),
        "per_agent_catch_rate": {
            i: (
                None
                if i == murderer_id
                else float(np.mean([s["baseline_voting"]["per_agent_catch_rate"][i] for s in per_seed]))
            )
            for i in range(n_agents)
        },
        "per_agent_clue_recall": {
            i: (
                float(np.mean([s["baseline_voting"]["per_agent_clue_recall"][i] for s in per_seed]))
                if per_seed[0]["baseline_voting"]["per_agent_clue_recall"][i] is not None
                else None
            )
            for i in range(n_agents)
        },
    }

    ax_base = fig.add_subplot(top_gs[0, 0])
    draw_topology_with_voting(
        ax_base,
        base_adj,
        title=f"A0. Baseline ({summary['baseline_topology']})",
        voting_info=base_avg_voting,
        murderer_id=murderer_id,
        is_winner=False,
    )

    for idx, s in enumerate(per_seed):
        ax_w = fig.add_subplot(top_gs[0, idx + 1])
        win_adj = np.array(s["winner_adj"], dtype=int)
        draw_topology_with_voting(
            ax_w,
            win_adj,
            title=f"A{idx + 1}. Seed {s['seed']} Winner [Best]",
            voting_info=s["winner_voting"],
            murderer_id=murderer_id,
            baseline_adj=base_adj,
            is_winner=True,
        )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#e53e3e", markersize=8.5, label=f"Murderer (P{murderer_id})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#ed8936", markersize=8.5, label="Watchdog Neighbor"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#3182ce", markersize=8.5, label="Outer Detective"),
        Line2D([0], [0], color="#1b9e77", lw=2.4, label="Evolved Shortcut"),
        Line2D([0], [0], color="#d95f02", lw=2.4, label="Murderer Link"),
        Line2D([0], [0], color="#e53e3e", lw=1.4, ls="--", alpha=0.45, label="Pruned Baseline Link"),
    ]
    ax_base.legend(
        handles=legend_handles,
        loc="upper left",
        bbox_to_anchor=(0.0, -0.04),
        ncol=6,
        fontsize=8.0,
        frameon=True,
    )

    # ------------------------------------------
    # BOTTOM ROW: 3 Analytical Panels (Heatmap, Trade-Off, Vote Distribution)
    # ------------------------------------------
    bot_gs = gridspec.GridSpecFromSubplotSpec(
        1, 3, subplot_spec=outer_gs[1], width_ratios=[1.15, 1.15, 0.95], wspace=0.28
    )

    # Panel B: Individual Detective Catch-Rate Progression Heatmap
    ax_hm = fig.add_subplot(bot_gs[0, 0])
    hm_mean = np.array(summary["detective_catch_heatmap"]["mean_pct"], dtype=float)
    hm_display = np.nan_to_num(hm_mean, nan=-1.0)

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_under("#fed7d7")
    im = ax_hm.imshow(hm_display, aspect="auto", cmap=cmap, vmin=0.0, vmax=100.0)

    ax_hm.set_xticks(np.arange(len(gens)))
    ax_hm.set_xticklabels(["Base" if g == 0 else f"G{g}" for g in gens], fontsize=8)
    ax_hm.set_yticks(np.arange(n_agents))
    y_labels = [
        f"P{i} (M)" if i == murderer_id else f"P{i}"
        for i in range(n_agents)
    ]
    ax_hm.set_yticklabels(y_labels, fontsize=8.5, fontweight="bold")
    ax_hm.grid(False)

    ax_hm.set_xticks(np.arange(-0.5, len(gens), 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, n_agents, 1), minor=True)
    ax_hm.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax_hm.tick_params(which="minor", bottom=False, left=False)

    for r_i in range(n_agents):
        for c_i in range(len(gens)):
            if r_i == murderer_id:
                ax_hm.text(
                    c_i, r_i, "—",
                    ha="center", va="center", color="#742a2a", fontsize=8, fontweight="bold"
                )
            else:
                val = hm_mean[r_i, c_i]
                txt_color = "white" if val >= 58.0 else "#1a202c"
                ax_hm.text(
                    c_i, r_i, f"{val:.0f}",
                    ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold"
                )

    cbar = fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.03)
    cbar.set_label("Catch Rate (%)", fontsize=8)
    cbar.ax.tick_params(labelsize=7.5)
    ax_hm.set_title("B. Detective Catch-Rate Progression (%)", fontweight="bold", fontsize=10)
    ax_hm.set_xlabel("Generation (Base → Final)")

    # Panel C: Clue Saturation vs. Decisive Conviction & Triadic Closure
    ax_tr = fig.add_subplot(bot_gs[0, 1])
    clue_m = np.array(c["clue_recall_mean"])
    clue_s = np.array(c["clue_recall_sd"])
    prec_m = np.array(c["voting_precision_mean"])
    prec_s = np.array(c["voting_precision_sd"])
    catch_m = np.array(c["catch_rate_mean"])
    catch_s = np.array(c["catch_rate_sd"])
    clust_m = np.array(c["clustering_mean"])

    l1 = ax_tr.plot(gens, clue_m, marker="d", lw=2.2, color="#1b9e77", label="Clue Saturation (%)")
    ax_tr.fill_between(gens, np.maximum(0.0, clue_m - clue_s), np.minimum(100.0, clue_m + clue_s), color="#1b9e77", alpha=0.14)

    l2 = ax_tr.plot(gens, prec_m, marker="s", lw=2.2, color="#805ad5", label="Voting Precision (%)")
    ax_tr.fill_between(gens, np.maximum(0.0, prec_m - prec_s), np.minimum(100.0, prec_m + prec_s), color="#805ad5", alpha=0.14)

    l3 = ax_tr.plot(gens, catch_m, marker="o", lw=2.4, color="#2b6cb0", label="Decisive Catch Rate (%)")
    ax_tr.fill_between(gens, np.maximum(0.0, catch_m - catch_s), np.minimum(100.0, catch_m + catch_s), color="#2b6cb0", alpha=0.14)

    ax_tr.set_ylabel("Percentage (%)", fontweight="bold")
    ax_tr.set_ylim(-5, 108)
    ax_tr.set_xlabel("Generation")
    ax_tr.set_xticks(gens)

    ax_tr_twin = ax_tr.twinx()
    l4 = ax_tr_twin.plot(
        gens, clust_m, marker="^", lw=1.9, ls="--", color="#d95f02", label="Clustering Coeff."
    )
    ax_tr_twin.set_ylabel("Triadic Closure (Clust.)", color="#d95f02", fontweight="bold")
    ax_tr_twin.set_ylim(-0.05, 0.85)
    ax_tr_twin.grid(False)

    lines = l1 + l2 + l3 + l4
    ax_tr.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="lower right")
    ax_tr.set_title("C. Clue Saturation vs. Decisive Conviction", fontweight="bold", fontsize=10)

    # Panel D: Aggregate Accusation Distribution (Baseline vs Evolved Winners)
    ax_vt = fig.add_subplot(bot_gs[0, 2])
    base_dist = summary["aggregate_vote_distribution"]["baseline"]
    win_dist = summary["aggregate_vote_distribution"]["winners"]
    players = list(range(n_agents))

    base_total = max(1, sum(base_dist.values()))
    win_total = max(1, sum(win_dist.values()))
    base_pcts = [100.0 * base_dist[p] / base_total for p in players]
    win_pcts = [100.0 * win_dist[p] / win_total for p in players]

    x = np.arange(n_agents)
    width = 0.38
    ax_vt.bar(x - width / 2, base_pcts, width, color="#a0aec0", label="Baseline Votes (%)")
    ax_vt.bar(x + width / 2, win_pcts, width, color="#3182ce", label="Evolved Winners (%)")
    ax_vt.axvline(murderer_id, color="#e53e3e", ls="--", lw=1.6, label=f"Culprit (P{murderer_id})")

    ax_vt.set_title("D. Suspect Vote Concentration", fontweight="bold", fontsize=10)
    ax_vt.set_xlabel("Accused Player ID")
    ax_vt.set_ylabel("Share of Detective Votes (%)")
    ax_vt.set_xticks(x)
    ax_vt.set_xticklabels([f"P{p}" for p in players], fontsize=8.5)
    ax_vt.legend(fontsize=7.5, loc="upper right")

    fig.suptitle(
        f"Evolved Topologies, Detective Conviction & Clue Saturation — Seeds {summary['seeds']}",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved main topologies & voting figure to: {out_png}")


def plot_per_seed_heatmaps(summary: Dict[str, Any], out_png: str) -> None:
    """
    Generates a synchronized side-by-side grid of individual detective catch-rate
    heatmaps for each seed (Gen 0 Baseline -> Final Gen) in the exact same style.
    """
    plt.style.use("seaborn-v0_8-whitegrid")
    per_seed = summary["per_seed"]
    n_seeds = len(per_seed)
    n_agents = summary["n_agents"]
    murderer_id = summary["murderer_id"]
    gens = summary["generations"]

    fig, axes = plt.subplots(
        1, n_seeds,
        figsize=(4.8 * n_seeds, 4.6),
        dpi=160,
        squeeze=False,
    )
    axes_flat = axes[0]

    cmap = plt.cm.YlGnBu.copy()
    cmap.set_under("#fed7d7")

    last_im = None
    for idx, s in enumerate(per_seed):
        ax = axes_flat[idx]
        mat = np.array(s["detective_catch_progression"], dtype=float)
        mat_disp = np.nan_to_num(mat, nan=-1.0)
        last_im = ax.imshow(mat_disp, aspect="auto", cmap=cmap, vmin=0.0, vmax=100.0)

        ax.set_xticks(np.arange(len(gens)))
        ax.set_xticklabels(["Base" if g == 0 else f"G{g}" for g in gens], fontsize=8)
        ax.set_yticks(np.arange(n_agents))
        ax.set_yticklabels(
            [f"P{i} (M)" if i == murderer_id else f"P{i}" for i in range(n_agents)],
            fontsize=8.5,
            fontweight="bold",
        )
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, len(gens), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_agents, 1), minor=True)
        ax.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
        ax.tick_params(which="minor", bottom=False, left=False)

        for r_i in range(n_agents):
            for c_i in range(len(gens)):
                if r_i == murderer_id:
                    ax.text(c_i, r_i, "—", ha="center", va="center", color="#742a2a", fontsize=8, fontweight="bold")
                else:
                    val = mat[r_i, c_i]
                    txt_color = "white" if val >= 58.0 else "#1a202c"
                    ax.text(c_i, r_i, f"{val:.0f}", ha="center", va="center", color=txt_color, fontsize=7.5, fontweight="bold")

        bv = s["baseline_voting"]
        wv = s["winner_voting"]
        ax.set_title(
            f"Seed {s['seed']} | Catch: {bv['catch_rate']:.0%} → {wv['catch_rate']:.0%}\n"
            f"Prec: {bv['voting_precision']:.0%} → {wv['voting_precision']:.0%} | "
            f"Clues: {bv['clue_recall']:.0%} → {wv['clue_recall']:.0%}",
            fontsize=9.5,
            fontweight="bold",
            pad=8,
        )
        ax.set_xlabel("Generation")

    if last_im is not None:
        cbar = fig.colorbar(last_im, ax=axes_flat.tolist(), fraction=0.025, pad=0.02)
        cbar.set_label("Detective Murderer-Catch Rate (%)", fontsize=8.5)

    fig.suptitle(
        f"Per-Seed Detective Catch-Rate Progression (Seeds {summary['seeds']})",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved per-seed detective heatmaps to: {out_png}")


# ==========================================
# 5. CONSOLE REPORT & CLI ENTRYPOINT
# ==========================================
def print_voting_and_topology_report(summary: Dict[str, Any]) -> None:
    print("=" * 88)
    print(f"TOPOLOGY, VOTING PRECISION & CLUE SATURATION REPORT | Seeds: {summary['seeds']}")
    print("=" * 88)

    print("\n1. PER-SEED VOTING PRECISION, CATCH RATE & STRUCTURAL TRADE-OFFS")
    header = (
        f"{'Seed':<6} | {'Catch':<11} | {'VotePrec':<11} | {'ConvMargin':<13} | "
        f"{'ClueRecall':<11} | {'Clust':<11} | {'Diam'}"
    )
    print(header)
    print("-" * len(header))

    for s in summary["per_seed"]:
        bv = s["baseline_voting"]
        wv = s["winner_voting"]
        bs = s["baseline_stats"]
        ws = s["winner_stats"]

        catch_str = f"{bv['catch_rate']:.0%}->{wv['catch_rate']:.0%}"
        prec_str = f"{bv['voting_precision']:.0%}->{wv['voting_precision']:.0%}"
        marg_str = f"{bv['conviction_margin']:+.2f}->{wv['conviction_margin']:+.2f}"
        clue_str = f"{bv['clue_recall']:.0%}->{wv['clue_recall']:.0%}"
        clust_str = f"{bs['clustering']:.2f}->{ws['clustering']:.2f}"
        diam_str = f"{bs['diameter']}->{ws['diameter']}"
        print(
            f"{s['seed']:<6} | {catch_str:<11} | {prec_str:<11} | {marg_str:<13} | "
            f"{clue_str:<11} | {clust_str:<11} | {diam_str}"
        )

    hm_mean = np.array(summary["detective_catch_heatmap"]["mean_pct"], dtype=float)
    hm_sd = np.array(summary["detective_catch_heatmap"]["sd_pct"], dtype=float)
    murderer_id = summary["murderer_id"]
    n_agents = summary["n_agents"]

    print("\n2. INDIVIDUAL DETECTIVE CATCH-RATE PROGRESSION (BASELINE -> FINAL GEN, MEAN ± SD)")
    for pid in range(n_agents):
        if pid == murderer_id:
            print(f"  P{pid} (Murderer) : [Culprit Node]")
        else:
            print(
                f"  P{pid} (Detective): {hm_mean[pid, 0]:5.1f}% ± {hm_sd[pid, 0]:4.1f}%  "
                f"--->  {hm_mean[pid, -1]:5.1f}% ± {hm_sd[pid, -1]:4.1f}%"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unified topology, voting precision, and detective heatmap analysis"
    )
    parser.add_argument(
        "json_files",
        nargs="*",
        help="Paths to evo_*.json files (defaults to finalized_evolutions/evo_*.json)",
    )
    parser.add_argument(
        "--out-dir",
        default=DEFAULT_RESULTS_DIR,
        help="Output directory for figures and structured JSON summary",
    )
    parser.add_argument(
        "--no-per-seed-heatmaps",
        action="store_true",
        help="Skip generating the separate per-seed detective heatmap grid",
    )
    args = parser.parse_args()

    files = (
        args.json_files
        if args.json_files
        else glob.glob(os.path.join(DEFAULT_RESULTS_DIR, "evo_*.json"))
    )
    if not files:
        print(f"No evo_*.json files found in {DEFAULT_RESULTS_DIR}. Pass paths explicitly.")
        sys.exit(1)

    runs = load_seed_files(files)
    summary = analyze_topologies_and_voting(runs)
    print_voting_and_topology_report(summary)

    os.makedirs(args.out_dir, exist_ok=True)
    main_png = os.path.join(args.out_dir, "topologies_and_voting_analysis.png")
    plot_topologies_and_voting_figure(summary, main_png)

    if not args.no_per_seed_heatmaps and len(runs) > 1:
        seed_hm_png = os.path.join(args.out_dir, "per_seed_detective_heatmaps.png")
        plot_per_seed_heatmaps(summary, seed_hm_png)

    json_out = os.path.join(args.out_dir, "topologies_and_voting_summary.json")
    with open(json_out, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved structured voting & topology summary to: {json_out}")