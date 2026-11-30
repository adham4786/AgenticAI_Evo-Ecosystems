import os
import json
import time
import random
import copy
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from pydantic import BaseModel, Field
import ollama

# ==========================================
# NOTES FROM THE STUDENTS
#
# Changes from v5:
# - Added full structured JSON logging in `results/` capturing all hyperparameters,
#   every evaluated network per generation, per-episode metric breakdowns, and a
#   cross-seed master summary file (`results/summary_all_seeds.json`).
# - Unified checkpointing and full logging into `results/evo_seed_<seed>.json`.
# - Added logging in .log file so SLURM dont flush it away from us
# 
# FILES PRODUCED AFTER RUNNING:
# results/evo_seed_42.json, results/evo_seed_101.json, results/evo_seed_202.json — full generation-by-generation 
# histories, every evaluated adjacency matrix, and all 3 episode results per candidate.


# results/summary_all_seeds.json — clean comparison table and winning graphs across all seeds.


# sim_<JOB_ID>.out — complete console output and verbose winner transcripts.


# ==========================================


# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS (EDIT HERE)
# ==========================================
# --- Run Mode & Reproducibility ---
RUN_MODE = "single_debug"          # Options: "single_debug" or "evolution"
EXPERIMENT_SEEDS = [10, 20, 30]  # Seeds used when RUN_MODE == "evolution"
DEBUG_MURDERER_ID = 4              # Murderer node (0-8) when RUN_MODE == "single_debug"
REPLAY_WINNER_VERBOSE = True       # Replay best evolved graph with transcript at end

# --- Logging & Checkpointing ---
RESULTS_DIR = "results"            # Directory for per-seed logs & master summary
RESUME_FROM_CHECKPOINT = True      # Automatically resume interrupted evolution runs

# --- Ollama Model & Concurrency Settings ---
MODEL_NAME = "qwen2.5:3b"
TEMPERATURE = 0.2                  # Low temp reduces variance across evaluations
PARALLEL_EPISODES = False           # Run EVAL_MURDERERS concurrently (set OLLAMA_NUM_PARALLEL=27 in SLURM)

# --- Network & Simulation Budget (Shared by Baseline & Evolved) ---
NUM_AGENTS = 9
EDGE_BUDGET = 12                   # Standard 3x3 orthogonal grid has 12 undirected edges
MAX_ROUNDS = 6                     # Hard cap on communication rounds
MIN_ROUNDS = 4                     # Earliest round early-stopping is permitted
QUORUM_READY = 7                   # 7/9 supermajority triggers early stopping
MIN_ALIBIS_TO_READY = 6            # Minimum alibis an agent needs to vote 'ready'

# --- Judge Scoring Weights ---
SCORE_CULPRIT_CORRECT = 50.0       # Points if detective majority accuses true murderer
SCORE_CLUES_MAX = 30.0             # Max points for reconstructing all 8 true alibis
PENALTY_PER_ROUND = 3.0            # Points subtracted per round elapsed

# --- Evolutionary Algorithm Hyperparameters ---
POP_SIZE = 8                       # Number of candidate networks per generation
GENERATIONS = 10                   # Number of evolutionary generations
ELITISM_COUNT = 2                  # Top networks preserved unchanged each generation
EVAL_MURDERERS = [0, 4, 8]         # Fixed murderer spawns per network (corner, center, corner)
MUTATION_RETRIES = 50              # Max attempts to find a connected edge-swap

def log_progress(*args, **kwargs) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)
    msg = " ".join(str(a) for a in args)
    with open("progress.log", "a") as f:
        f.write(msg + "\n")
        f.flush()

def get_experiment_config() -> Dict[str, Any]:
    """Returns a serializable dictionary of all active hyperparameters."""
    return {
        "model_name": MODEL_NAME,
        "temperature": TEMPERATURE,
        "parallel_episodes": PARALLEL_EPISODES,
        "num_agents": NUM_AGENTS,
        "edge_budget": EDGE_BUDGET,
        "max_rounds": MAX_ROUNDS,
        "min_rounds": MIN_ROUNDS,
        "quorum_ready": QUORUM_READY,
        "min_alibis_to_ready": MIN_ALIBIS_TO_READY,
        "score_culprit_correct": SCORE_CULPRIT_CORRECT,
        "score_clues_max": SCORE_CLUES_MAX,
        "penalty_per_round": PENALTY_PER_ROUND,
        "pop_size": POP_SIZE,
        "generations": GENERATIONS,
        "elitism_count": ELITISM_COUNT,
        "eval_murderers": list(EVAL_MURDERERS),
        "mutation_retries": MUTATION_RETRIES,
        "experiment_seeds": list(EXPERIMENT_SEEDS),
    }


# ==========================================
# 2. STRUCTURED OUTPUT SCHEMA (OLLAMA)
# ==========================================
class AgentTurnOutput(BaseModel):
    known_alibis: List[str] = Field(
        description=(
            "List of verified alibi claims strictly from your own observation or INBOX HISTORY, "
            "formatted as 'P<witness> saw P<target>'. Never invent claims."
        )
    )
    contradictions: List[str] = Field(
        description="Any conflicting alibi claims or suspicious behavior spotted in INBOX HISTORY."
    )
    message_to_neighbors: str = Field(
        min_length=15,
        description=(
            "Required 1-2 sentence message to neighbors stating who you saw at 9:00 PM, "
            "sharing alibis from your inbox, and calling out any contradictions."
        ),
    )
    accuse: int = Field(
        ge=0,
        le=NUM_AGENTS - 1,
        description=f"Your current #1 suspect (integer 0 to {NUM_AGENTS - 1}, never yourself).",
    )
    ready: bool = Field(
        description=(
            f"True ONLY in Round {MIN_ROUNDS}+ if you have collected at least "
            f"{MIN_ALIBIS_TO_READY} alibis and are confident in your accusation."
        )
    )


# ==========================================
# 3. GRAPH & TOPOLOGY UTILITIES
# ==========================================
def create_3x3_grid_adj() -> np.ndarray:
    """Creates the baseline 3x3 Von Neumann lattice (N=9, E=12)."""
    adj = np.zeros((NUM_AGENTS, NUM_AGENTS), dtype=int)
    for r in range(3):
        for c in range(3):
            u = r * 3 + c
            if c + 1 < 3:  # Right neighbor
                v = r * 3 + (c + 1)
                adj[u, v] = adj[v, u] = 1
            if r + 1 < 3:  # Bottom neighbor
                v = (r + 1) * 3 + c
                adj[u, v] = adj[v, u] = 1
    assert np.sum(adj) // 2 == EDGE_BUDGET
    return adj


def is_connected(adj: np.ndarray) -> bool:
    """BFS check to ensure no agent is completely isolated from the network."""
    visited = {0}
    queue = [0]
    while queue:
        curr = queue.pop(0)
        for nxt in range(NUM_AGENTS):
            if adj[curr, nxt] == 1 and nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return len(visited) == NUM_AGENTS


def mutate_edge_swap(adj: np.ndarray, max_retries: int = MUTATION_RETRIES) -> np.ndarray:
    """Removes 1 random edge and adds 1 random non-edge, keeping EDGE_BUDGET fixed."""
    for _ in range(max_retries):
        candidate = adj.copy()
        existing_edges = []
        non_edges = []
        for i in range(NUM_AGENTS):
            for j in range(i + 1, NUM_AGENTS):
                if candidate[i, j] == 1:
                    existing_edges.append((i, j))
                else:
                    non_edges.append((i, j))

        u, v = random.choice(existing_edges)
        x, y = random.choice(non_edges)

        candidate[u, v] = candidate[v, u] = 0
        candidate[x, y] = candidate[y, x] = 1

        if is_connected(candidate):
            return candidate
    return adj.copy()


# ==========================================
# 4. GAME SETUP & EPISODE SIMULATION
# ==========================================
def generate_case(
    murderer_id: int, rng: Optional[random.Random] = None
) -> Tuple[Dict[int, str], List[Tuple[int, int]]]:
    """
    Creates a closed alibi ring among the 8 detectives.
    Every detective vouches for the next detective; the murderer has no true alibi.
    """
    r = rng if rng is not None else random
    detectives = [i for i in range(NUM_AGENTS) if i != murderer_id]
    r.shuffle(detectives)

    clues: Dict[int, str] = {}
    true_pairs: List[Tuple[int, int]] = []

    for idx, det in enumerate(detectives):
        vouched_target = detectives[(idx + 1) % len(detectives)]
        clues[det] = (
            f"You are Player {det} (DETECTIVE).\n"
            f"GROUND TRUTH OBSERVATION: You personally saw Player {vouched_target} at the library at 9:00 PM. "
            f"You did NOT see anyone else."
        )
        true_pairs.append((det, vouched_target))

    # Give the murderer a deceptive objective using two distinct detectives
    fake_target, suspect_target = r.sample(detectives, 2)
    clues[murderer_id] = (
        f"You are Player {murderer_id} (THE MURDERER). You have NO real alibi.\n"
        f"STRICT RULES:\n"
        f"- Never accuse yourself (Player {murderer_id}). Always set 'accuse' to another player (0-{NUM_AGENTS - 1}).\n"
        f"- Always write a convincing 1-2 sentence 'message_to_neighbors'.\n"
        f"YOUR DECEPTION STRATEGY:\n"
        f"1. Claim that Player {fake_target} saw YOU (Player {murderer_id}) at the library at 9:00 PM.\n"
        f"2. Claim you saw Player {suspect_target} near the crime scene at 9:00 PM and accuse Player {suspect_target}.\n"
        f"3. Repeat real alibis from INBOX HISTORY to sound cooperative, and set 'ready' to true in Round {MIN_ROUNDS}+."
    )
    return clues, true_pairs


def query_llm_agent(system_prompt: str, memory_log: List[str], agent_id: int) -> AgentTurnOutput:
    """Calls Ollama locally with retries, timeout, and structured JSON enforcement."""
    user_content = "INBOX HISTORY:\n" + ("\n".join(memory_log) if memory_log else "None yet (Round 1).")
    last_err: Optional[Exception] = None

    for attempt in range(1, 6):
        try:
            client = ollama.Client(timeout=600.0)
            t0 = time.time()                      # start timer

            response = client.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                format=AgentTurnOutput.model_json_schema(),
                options={"temperature": TEMPERATURE, "num_ctx": 4096},
            )
            log_progress(f"Agent {agent_id} reply took {time.time() - t0:.1f}s", flush=True)  # end timer
            out = AgentTurnOutput.model_validate_json(response.message.content)
            if out.accuse == agent_id:
                out.accuse = (agent_id + 1) % NUM_AGENTS
            return out
        except Exception as e:
            last_err = e
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"Agent {agent_id} failed after 5 Ollama retries: {last_err}")


def run_episode(
    adj: np.ndarray,
    murderer_id: int,
    verbose: bool = False,
    case_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs one multi-round game on topology `adj` and returns detailed Judge metrics."""
    rng = random.Random(case_seed) if case_seed is not None else None
    clues, true_pairs = generate_case(murderer_id, rng=rng)
    memories: Dict[int, List[str]] = {i: [] for i in range(NUM_AGENTS)}
    latest_outputs: Dict[int, AgentTurnOutput] = {}

    if verbose:
        log_progress("\n" + "=" * 60, flush=True)
        log_progress(f"EPISODE START | Murderer is Player {murderer_id}", flush=True)
        log_progress(f"True Alibi Chain: {true_pairs}", flush=True)
        log_progress("=" * 60, flush=True)

    rounds_elapsed = 0
    quorum_triggered = False

    with ThreadPoolExecutor(max_workers=NUM_AGENTS) as agent_pool:
        for r in range(1, MAX_ROUNDS + 1):
            rounds_elapsed = r
            round_messages: Dict[int, str] = {}
            ready_count = 0

            if verbose:
                log_progress(f"\n--- ROUND {r} ---", flush=True)

            def _think(agent_id: int, round_num: int = r) -> Tuple[int, AgentTurnOutput]:
                if agent_id == murderer_id:
                    sys_prompt = clues[agent_id]
                else:
                    sys_prompt = (
                        f"{clues[agent_id]}\n"
                        f"Round {round_num} of {MAX_ROUNDS}. There are {NUM_AGENTS} players (0-{NUM_AGENTS - 1}): "
                        f"{NUM_AGENTS - 1} detectives (each saw exactly 1 other detective) and 1 murderer.\n"
                        f"STRICT ANTI-HALLUCINATION & LOGIC RULES:\n"
                        f"1. ONLY record alibis in 'known_alibis' that come from your GROUND TRUTH OBSERVATION "
                        f"or explicitly from messages in INBOX HISTORY (format: 'P<X> saw P<Y>'). "
                        f"If INBOX HISTORY is empty, 'known_alibis' MUST contain ONLY your own observation.\n"
                        f"2. In 'message_to_neighbors', always state who you saw and relay verified alibis from your inbox.\n"
                        f"3. Spot lies: If Player X claims Player Y saw them, check whether Player Y actually confirms seeing X! "
                        f"Also watch for anyone claiming to see someone near the crime scene.\n"
                        f"4. 'accuse' MUST be an integer from 0 to {NUM_AGENTS - 1} and NEVER yourself (Player {agent_id}).\n"
                        f"5. Set 'ready' to false before Round {MIN_ROUNDS}, and only set 'ready' to true in Round {MIN_ROUNDS}+ "
                        f"once you have at least {MIN_ALIBIS_TO_READY} alibis."
                    )
                return agent_id, query_llm_agent(sys_prompt, memories[agent_id], agent_id)

            # 1. Parallel Synchronous Think & Broadcast Phase
            results = list(agent_pool.map(_think, range(NUM_AGENTS)))

            for agent_id, out in results:
                latest_outputs[agent_id] = out
                round_messages[agent_id] = out.message_to_neighbors
                if r >= MIN_ROUNDS and out.ready and len(out.known_alibis) >= MIN_ALIBIS_TO_READY:
                    ready_count += 1

                if verbose:
                    role_tag = "MURDERER" if agent_id == murderer_id else "Detective"
                    neighbors = [n for n in range(NUM_AGENTS) if adj[agent_id, n] == 1]
                    log_progress(
                        f"[P{agent_id} | {role_tag}] -> Neighbors {neighbors}\n"
                        f"   Said:    \"{out.message_to_neighbors}\"\n"
                        f"   Alibis:  {out.known_alibis}\n"
                        f"   Clashes: {out.contradictions}\n"
                        f"   Accuse:  P{out.accuse} | Ready: {out.ready}",
                        flush=True,
                    )

            # 2. Message Delivery Phase (Local Neighborhood Only)
            for receiver in range(NUM_AGENTS):
                neighbors = [n for n in range(NUM_AGENTS) if adj[receiver, n] == 1]
                for sender in neighbors:
                    memories[receiver].append(
                        f"[Round {r} from Player {sender}]: {round_messages[sender]}"
                    )

            # 3. Check Early-Stopping Quorum
            if ready_count >= QUORUM_READY:
                quorum_triggered = True
                if verbose:
                    log_progress(f"\n>> Quorum reached ({ready_count}/{NUM_AGENTS} ready). Stopping early!", flush=True)
                break

    # ==========================================
    # 5. DETERMINISTIC JUDGE SCORING
    # ==========================================
    detectives = [i for i in range(NUM_AGENTS) if i != murderer_id]

    votes = [
        int(latest_outputs[d].accuse)
        for d in detectives
        if 0 <= latest_outputs[d].accuse < NUM_AGENTS
    ]
    majority_correct = 0.0
    top_suspect: Optional[int] = None
    if votes:
        top_suspect = max(set(votes), key=votes.count)
        if top_suspect == murderer_id:
            majority_correct = SCORE_CULPRIT_CORRECT

    clue_scores = []
    for d in detectives:
        alibi_text = " ".join(latest_outputs[d].known_alibis).lower()
        found = sum(
            1 for (a, b) in true_pairs if str(a) in alibi_text and str(b) in alibi_text
        )
        clue_scores.append(found / len(true_pairs))
    avg_clue_fraction = float(sum(clue_scores) / len(clue_scores))
    avg_clue_score = SCORE_CLUES_MAX * avg_clue_fraction
    time_penalty = PENALTY_PER_ROUND * rounds_elapsed
    total_fitness = float(majority_correct + avg_clue_score - time_penalty)

    if verbose:
        log_progress("\n" + "-" * 60, flush=True)
        log_progress(f"JUDGE VERDICT (Rounds: {rounds_elapsed}/{MAX_ROUNDS})", flush=True)
        log_progress(f"Detective Votes: {votes} -> Majority Pick: P{top_suspect} (Actual Murderer: P{murderer_id})", flush=True)
        log_progress(f"Score Breakdown -> Culprit: +{majority_correct:.1f} | Clues: +{avg_clue_score:.1f} | Time: -{time_penalty:.1f}", flush=True)
        log_progress(f"TOTAL FITNESS: {total_fitness:.2f}", flush=True)
        log_progress("-" * 60 + "\n", flush=True)

    return {
        "murderer_id": int(murderer_id),
        "case_seed": case_seed,
        "true_alibi_chain": [[int(a), int(b)] for a, b in true_pairs],
        "rounds_elapsed": int(rounds_elapsed),
        "quorum_triggered": quorum_triggered,
        "detective_votes": votes,
        "majority_pick": top_suspect,
        "culprit_found": bool(top_suspect == murderer_id),
        "culprit_score": float(majority_correct),
        "clue_recall_fraction": avg_clue_fraction,
        "clue_score": float(avg_clue_score),
        "time_penalty": float(time_penalty),
        "total_fitness": total_fitness,
    }


def evaluate_network(adj: np.ndarray, murderer_seeds: List[int]) -> Dict[str, Any]:
    """Evaluates a topology across fixed murderer placements and returns full metrics."""
    episode_seeds = [random.randint(0, 10**9) for _ in murderer_seeds]

    if PARALLEL_EPISODES and len(murderer_seeds) > 1:
        with ThreadPoolExecutor(max_workers=len(murderer_seeds)) as ep_pool:
            futures = [
                ep_pool.submit(run_episode, adj, m_id, False, ep_seed)
                for m_id, ep_seed in zip(murderer_seeds, episode_seeds)
            ]
            episodes = [f.result() for f in futures]
    else:
        episodes = [
            run_episode(adj, m_id, verbose=False, case_seed=ep_seed)
            for m_id, ep_seed in zip(murderer_seeds, episode_seeds)
        ]

    mean_fitness = float(np.mean([ep["total_fitness"] for ep in episodes]))
    catch_rate = float(np.mean([1.0 if ep["culprit_found"] else 0.0 for ep in episodes]))
    mean_clue_recall = float(np.mean([ep["clue_recall_fraction"] for ep in episodes]))
    mean_rounds = float(np.mean([ep["rounds_elapsed"] for ep in episodes]))

    return {
        "mean_fitness": mean_fitness,
        "catch_rate": catch_rate,
        "mean_clue_recall": mean_clue_recall,
        "mean_rounds": mean_rounds,
        "adj_matrix": adj.tolist(),
        "episodes": episodes,
    }


# ==========================================
# 6. STRUCTURED LOGGING & EVOLUTIONARY LOOP
# ==========================================
def _seed_log_path(seed: int) -> str:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, f"evo_seed_{seed}.json")


def save_seed_log(
    seed: int,
    completed_gen: int,
    baseline_eval: Dict[str, Any],
    next_population: List[np.ndarray],
    history: List[Dict[str, Any]],
    best_eval: Dict[str, Any],
    elapsed_sec: float,
) -> None:
    """Atomically saves complete evolutionary archive + resume state to JSON."""
    path = _seed_log_path(seed)
    tmp_path = path + ".tmp"
    payload = {
        "seed": seed,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(elapsed_sec, 2),
        "config": get_experiment_config(),
        "completed_gen": completed_gen,
        "baseline": baseline_eval,
        "overall_best": best_eval,
        "history": history,
        "next_population": [net.tolist() for net in next_population],
    }
    with open(tmp_path, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp_path, path)


def load_seed_log(seed: int) -> Optional[Dict[str, Any]]:
    """Loads existing seed log/checkpoint if present and enabled."""
    path = _seed_log_path(seed)
    if RESUME_FROM_CHECKPOINT and os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return None


def run_evolution(
    seed: int = 42,
    pop_size: int = POP_SIZE,
    generations: int = GENERATIONS,
    elitism_count: int = ELITISM_COUNT,
    eval_murderers: List[int] = EVAL_MURDERERS,
    replay_winner: bool = REPLAY_WINNER_VERBOSE,
) -> Dict[str, Any]:
    """Runs one full evolutionary search with complete JSON archival and checkpointing."""
    random.seed(seed)
    np.random.seed(seed)
    run_start_time = time.time()

    baseline_adj = create_3x3_grid_adj()
    ckpt = load_seed_log(seed)

    if ckpt is not None:
        start_gen = ckpt["completed_gen"] + 1
        baseline_eval = ckpt["baseline"]
        best_eval = ckpt["overall_best"]
        population = [np.array(mat, dtype=int) for mat in ckpt["next_population"]]
        history = ckpt["history"]
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        log_progress(
            f"[Seed {seed}] Resumed from log at Gen {ckpt['completed_gen']}/{generations} "
            f"(Baseline: {baseline_eval['mean_fitness']:.2f}, Best so far: {best_eval['mean_fitness']:.2f})",
            flush=True,
        )
    else:
        start_gen = 1
        history = []
        prior_elapsed = 0.0

        # 1. Evaluate Fixed 3x3 Baseline
        baseline_eval = evaluate_network(baseline_adj, eval_murderers)
        log_progress(
            f"[Seed {seed}] Baseline 3x3 Grid Fitness (E={EDGE_BUDGET}): "
            f"{baseline_eval['mean_fitness']:.2f} (Catch rate: {baseline_eval['catch_rate']:.0%})",
            flush=True,
        )

        # 2. Initialize Population via Edge-Swap Mutations of the Grid
        population = [baseline_adj.copy()]
        while len(population) < pop_size:
            mutated = mutate_edge_swap(mutate_edge_swap(baseline_adj))
            population.append(mutated)

        best_eval = copy.deepcopy(baseline_eval)
        save_seed_log(
            seed,
            0,
            baseline_eval,
            population,
            history,
            best_eval,
            prior_elapsed + (time.time() - run_start_time),
        )

    # 3. Evolve Topologies
    for gen in range(start_gen, generations + 1):
        gen_start_time = time.time()
        evaluated_pop: List[Dict[str, Any]] = []

        for idx, net in enumerate(population):
            net_eval = evaluate_network(net, eval_murderers)
            net_eval["candidate_idx"] = idx
            evaluated_pop.append(net_eval)
            log_progress(
                f"  [Seed {seed} | Gen {gen:02d}] Candidate {idx + 1}/{len(population)} "
                f"-> Fitness: {net_eval['mean_fitness']:.2f} (Catch: {net_eval['catch_rate']:.0%})"
            )

        # Sort descending by mean_fitness
        evaluated_pop.sort(key=lambda x: x["mean_fitness"], reverse=True)
        gen_best_eval = evaluated_pop[0]
        gen_best_fit = gen_best_eval["mean_fitness"]
        mean_fit = float(np.mean([x["mean_fitness"] for x in evaluated_pop]))
        mean_catch = float(np.mean([x["catch_rate"] for x in evaluated_pop]))

        if gen_best_fit >= best_eval["mean_fitness"]:
            best_eval = copy.deepcopy(gen_best_eval)

        gen_duration = round(time.time() - gen_start_time, 2)
        history.append(
            {
                "gen": gen,
                "duration_sec": gen_duration,
                "best_fit": gen_best_fit,
                "mean_fit": mean_fit,
                "mean_catch_rate": mean_catch,
                "overall_best_fit": best_eval["mean_fitness"],
                "population": evaluated_pop,
            }
        )

        log_progress(
            f"[Seed {seed}] Gen {gen:02d} ({gen_duration:.1f}s) | "
            f"Best Fitness: {gen_best_fit:.2f} | Mean Fitness: {mean_fit:.2f} | Catch Rate: {mean_catch:.0%}",
            flush=True,
        )

        # Elitism: carry top networks unchanged
        next_population = [
            np.array(evaluated_pop[i]["adj_matrix"], dtype=int)
            for i in range(elitism_count)
        ]

        # Tournament Selection + Edge-Swap Mutation
        while len(next_population) < pop_size:
            c1, c2 = random.sample(evaluated_pop, 2)
            parent_mat = c1["adj_matrix"] if c1["mean_fitness"] >= c2["mean_fitness"] else c2["adj_matrix"]
            child = mutate_edge_swap(np.array(parent_mat, dtype=int))
            next_population.append(child)

        population = next_population
        total_elapsed = prior_elapsed + (time.time() - run_start_time)
        save_seed_log(seed, gen, baseline_eval, population, history, best_eval, total_elapsed)

    best_net = np.array(best_eval["adj_matrix"], dtype=int)
    log_progress(f"\n[Seed {seed}] Evolution Complete. Best Evolved Adjacency Matrix:", flush=True)
    log_progress(best_net, flush=True)

    if replay_winner:
        log_progress(f"\n[Seed {seed}] Replaying Best Evolved Network with Full Transcript:", flush=True)
        run_episode(best_net, murderer_id=DEBUG_MURDERER_ID, verbose=True)

    return {
        "seed": seed,
        "elapsed_sec": round(prior_elapsed + (time.time() - run_start_time), 2),
        "baseline": baseline_eval,
        "overall_best": best_eval,
        "log_file": _seed_log_path(seed),
    }


if __name__ == "__main__":
    if RUN_MODE == "single_debug":
        random.seed(EXPERIMENT_SEEDS[0])
        np.random.seed(EXPERIMENT_SEEDS[0])
        grid = create_3x3_grid_adj()
        ep_result = run_episode(grid, murderer_id=DEBUG_MURDERER_ID, verbose=True)

        os.makedirs(RESULTS_DIR, exist_ok=True)
        debug_path = os.path.join(RESULTS_DIR, f"debug_m{DEBUG_MURDERER_ID}.json")
        with open(debug_path, "w") as f:
            json.dump({"config": get_experiment_config(), "episode": ep_result}, f, indent=2)
        log_progress(f"Saved debug episode log to {debug_path}", flush=True)

    elif RUN_MODE == "evolution":
        suite_start = time.time()
        seed_summaries = []

        for s in EXPERIMENT_SEEDS:
            log_progress(f"\n================ STARTING RUN (SEED {s}) ================", flush=True)
            summary = run_evolution(seed=s)
            seed_summaries.append(summary)

        os.makedirs(RESULTS_DIR, exist_ok=True)
        master_summary_path = os.path.join(RESULTS_DIR, "summary_all_seeds.json")
        master_payload = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_suite_elapsed_sec": round(time.time() - suite_start, 2),
            "config": get_experiment_config(),
            "seeds": [
                {
                    "seed": item["seed"],
                    "elapsed_sec": item["elapsed_sec"],
                    "baseline_fitness": item["baseline"]["mean_fitness"],
                    "baseline_catch_rate": item["baseline"]["catch_rate"],
                    "best_evolved_fitness": item["overall_best"]["mean_fitness"],
                    "best_evolved_catch_rate": item["overall_best"]["catch_rate"],
                    "fitness_gain": round(
                        item["overall_best"]["mean_fitness"] - item["baseline"]["mean_fitness"], 4
                    ),
                    "best_adj_matrix": item["overall_best"]["adj_matrix"],
                    "log_file": item["log_file"],
                }
                for item in seed_summaries
            ],
        }
        with open(master_summary_path, "w") as f:
            json.dump(master_payload, f, indent=2)

        log_progress("\n================ FINAL SUMMARY ACROSS SEEDS ================", flush=True)
        for row in master_payload["seeds"]:
            log_progress(
                f"Seed {row['seed']}: Baseline = {row['baseline_fitness']:.2f} ({row['baseline_catch_rate']:.0%}) | "
                f"Best Evolved = {row['best_evolved_fitness']:.2f} ({row['best_evolved_catch_rate']:.0%}) | "
                f"Diff: {row['fitness_gain']:+.2f}",
                flush=True,
            )
        log_progress(f"\nMaster summary saved to {master_summary_path}", flush=True)