import os
import sys
import json
import time
import random
import copy
import platform
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from pydantic import BaseModel, Field
import ollama


# ==========================================
# NOTES FROM THE STUDENTS
#
# Difference form v6:
# 
# 
# - Added snake initial starting point
# - More parameteres, MIN_MURDERER_DEG, EDGE_BUDGET, MIN_EDGE
# 



# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS (EDIT HERE)
# ==========================================
# --- Run Mode & Reproducibility ---
RUN_MODE = "evolution"             # Options: "single_debug" or "evolution"
EXPERIMENT_SEEDS = [32]            # Set to 1 seed per manual run (e.g., [32], then [64], then [128])
                                   # Tip: You can also override via CLI: `python simulation.py 64`
DEBUG_MURDERER_ID = 4              # Murderer node (0-8) when RUN_MODE == "single_debug"
REPLAY_WINNER_VERBOSE = True       # Replay best evolved graph with transcript at end

# --- Logging & Checkpointing ---
RESULTS_DIR = "results"            # Directory for per-seed logs & summary
RESUME_FROM_CHECKPOINT = True      # Automatically resume interrupted evolution runs

# --- Ollama Model & Concurrency Settings ---
MODEL_NAME = "qwen2.5:3b"
TEMPERATURE = 0.2                  # Low temp reduces variance across evaluations
PARALLEL_EPISODES = False          # Keep 9 concurrent agents/round (faster & prevents socket drops)

# --- Network & Simulation Budget (Shared by Baseline & Evolved) ---
NUM_AGENTS = 9
BASELINE_TOPOLOGY = "snake"        # Options: "snake" (bad high-diameter start) or "grid" (3x3 lattice)
MIN_EDGE = NUM_AGENTS - 1          # 8 edges minimum required for a connected 9-node graph
EDGE_BUDGET = 12                   # Maximum allowed undirected edges (set 8..36; e.g., 10 or 12)
MIN_MURDERER_DEG = 2               # Minimum degree required for every node in EVAL_MURDERERS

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
EVAL_MURDERERS = [4, 4, 4]         # Fixed murderer at center chokepoint (3 independent alibi shuffles)
MUTATION_MIN_STEPS = 1             # Minimum valid edge edits per mutation (set >=2 for larger jumps)
MUTATION_MAX_STEPS = 1             # Maximum valid edge edits per mutation
MUTATION_RETRIES = 50              # Max attempts per step to find a valid connected mutation

# Optional CLI seed override: `python simulation.py 64`
if len(sys.argv) > 1:
    EXPERIMENT_SEEDS = [int(sys.argv[1])]

PROGRESS_LOG_FILE = (
    f"progress_seed_{EXPERIMENT_SEEDS[0]}.log"
    if len(EXPERIMENT_SEEDS) == 1
    else "progress.log"
)


def log_progress(*args, **kwargs) -> None:
    kwargs.setdefault("flush", True)
    print(*args, **kwargs)
    msg = " ".join(str(a) for a in args)
    with open(PROGRESS_LOG_FILE, "a") as f:
        f.write(msg + "\n")
        f.flush()


def get_runtime_env() -> Dict[str, Any]:
    """Captures SLURM and host environment metadata for reproducibility."""
    return {
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_job_name": os.environ.get("SLURM_JOB_NAME"),
        "slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
        "slurm_nodelist": os.environ.get("SLURM_NODELIST"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "ollama_num_parallel": os.environ.get("OLLAMA_NUM_PARALLEL"),
    }


def get_experiment_config() -> Dict[str, Any]:
    """Returns a serializable dictionary of all active hyperparameters."""
    return {
        "model_name": MODEL_NAME,
        "temperature": TEMPERATURE,
        "parallel_episodes": PARALLEL_EPISODES,
        "num_agents": NUM_AGENTS,
        "baseline_topology": BASELINE_TOPOLOGY,
        "min_edge": MIN_EDGE,
        "edge_budget": EDGE_BUDGET,
        "min_murderer_deg": MIN_MURDERER_DEG,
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
        "mutation_min_steps": MUTATION_MIN_STEPS,
        "mutation_max_steps": MUTATION_MAX_STEPS,
        "mutation_retries": MUTATION_RETRIES,
        "experiment_seeds": list(EXPERIMENT_SEEDS),
    }


# ==========================================
# 2. STRUCTURED OUTPUT SCHEMA (OLLAMA)
# ==========================================
class AgentTurnOutput(BaseModel):
    known_alibis: List[str]
    contradictions: List[str]
    message_to_neighbors: str = Field(min_length=15)
    accuse: int = Field(ge=0, le=NUM_AGENTS - 1)
    ready: bool


# ==========================================
# 3. GRAPH & TOPOLOGY UTILITIES
# ==========================================
def count_edges(adj: np.ndarray) -> int:
    return int(np.sum(adj)) // 2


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


def is_valid_topology(adj: np.ndarray) -> bool:
    """Checks connectivity, edge count bounds [MIN_EDGE, EDGE_BUDGET], and murderer degree."""
    e = count_edges(adj)
    if e < MIN_EDGE or e > EDGE_BUDGET:
        return False
    if not is_connected(adj):
        return False
    return all(int(np.sum(adj[m])) >= MIN_MURDERER_DEG for m in EVAL_MURDERERS)


def create_3x3_grid_adj() -> np.ndarray:
    """Creates the baseline 3x3 Von Neumann lattice (N=9, E=12)."""
    adj = np.zeros((NUM_AGENTS, NUM_AGENTS), dtype=int)
    for r in range(3):
        for c in range(3):
            u = r * 3 + c
            if c + 1 < 3:
                v = r * 3 + (c + 1)
                adj[u, v] = adj[v, u] = 1
            if r + 1 < 3:
                v = (r + 1) * 3 + c
                adj[u, v] = adj[v, u] = 1
    return adj


def create_snake_path_adj() -> np.ndarray:
    """
    Creates the 9-node Hamiltonian snake path: 0-1-2-5-4-3-6-7-8 (E=8, Diameter=8).
    If MIN_MURDERER_DEG > 1 and an endpoint is in EVAL_MURDERERS, adds minimal
    local end-chords so every node in EVAL_MURDERERS satisfies MIN_MURDERER_DEG.
    """
    adj = np.zeros((NUM_AGENTS, NUM_AGENTS), dtype=int)
    snake_order = [0, 1, 2, 5, 4, 3, 6, 7, 8]
    for i in range(len(snake_order) - 1):
        u, v = snake_order[i], snake_order[i + 1]
        adj[u, v] = adj[v, u] = 1

    for m in EVAL_MURDERERS:
        while int(np.sum(adj[m])) < MIN_MURDERER_DEG and count_edges(adj) < EDGE_BUDGET:
            idx = snake_order.index(m)
            candidates = []
            for offset in (-2, 2, -3, 3, -1, 1):
                if 0 <= idx + offset < len(snake_order):
                    nbr = snake_order[idx + offset]
                    if nbr != m and adj[m, nbr] == 0:
                        candidates.append(nbr)
            if not candidates:
                break
            chosen = candidates[0]
            adj[m, chosen] = adj[chosen, m] = 1

    assert is_valid_topology(adj), (
        f"Snake baseline invalid (E={count_edges(adj)}, MIN_EDGE={MIN_EDGE}, "
        f"EDGE_BUDGET={EDGE_BUDGET}, MIN_MURDERER_DEG={MIN_MURDERER_DEG})"
    )
    return adj


def create_baseline_adj() -> np.ndarray:
    """Returns the configured starting topology."""
    if BASELINE_TOPOLOGY == "snake":
        return create_snake_path_adj()
    if BASELINE_TOPOLOGY == "grid":
        adj = create_3x3_grid_adj()
        assert is_valid_topology(adj), "3x3 grid violates MIN_EDGE / EDGE_BUDGET / MIN_MURDERER_DEG"
        return adj
    raise ValueError(f"Unknown BASELINE_TOPOLOGY: {BASELINE_TOPOLOGY}")


def _single_mutation_step(
    adj: np.ndarray, max_retries: int = MUTATION_RETRIES
) -> Tuple[np.ndarray, Optional[Dict[str, Any]]]:
    """Applies 1 valid topological edit (add, remove, or swap) and returns (new_adj, step_log)."""
    for _ in range(max_retries):
        candidate = adj.copy()
        existing_edges = [
            (i, j) for i in range(NUM_AGENTS) for j in range(i + 1, NUM_AGENTS) if candidate[i, j] == 1
        ]
        non_edges = [
            (i, j) for i in range(NUM_AGENTS) for j in range(i + 1, NUM_AGENTS) if candidate[i, j] == 0
        ]
        num_edges = len(existing_edges)

        moves = ["swap"]
        if num_edges < EDGE_BUDGET and non_edges:
            moves.append("add")
        if num_edges > MIN_EDGE and existing_edges:
            moves.append("remove")

        move = random.choice(moves)
        if move == "add":
            x, y = random.choice(non_edges)
            candidate[x, y] = candidate[y, x] = 1
            step_info: Dict[str, Any] = {"op": "add", "added": [int(x), int(y)]}
        elif move == "remove":
            u, v = random.choice(existing_edges)
            candidate[u, v] = candidate[v, u] = 0
            step_info = {"op": "remove", "removed": [int(u), int(v)]}
        else:  # "swap"
            u, v = random.choice(existing_edges)
            x, y = random.choice(non_edges)
            candidate[u, v] = candidate[v, u] = 0
            candidate[x, y] = candidate[y, x] = 1
            step_info = {
                "op": "swap",
                "removed": [int(u), int(v)],
                "added": [int(x), int(y)],
            }

        if is_valid_topology(candidate):
            return candidate, step_info

    return adj.copy(), None


def mutate_topology(
    adj: np.ndarray,
    min_steps: int = MUTATION_MIN_STEPS,
    max_steps: int = MUTATION_MAX_STEPS,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Applies between `min_steps` and `max_steps` sequential valid edge mutations and logs each step."""
    steps = random.randint(min_steps, max_steps)
    current = adj.copy()
    applied_steps: List[Dict[str, Any]] = []
    for _ in range(steps):
        current, step_info = _single_mutation_step(current)
        if step_info is not None:
            applied_steps.append(step_info)
    return current, applied_steps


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

OLLAMA_CLIENT = ollama.Client(timeout=600.0)


def query_llm_agent(system_prompt: str, memory_log: List[str], agent_id: int) -> AgentTurnOutput:
    """Calls Ollama locally with retries, longer timeout, and structured JSON enforcement."""
    user_content = "INBOX HISTORY:\n" + ("\n".join(memory_log) if memory_log else "None yet (Round 1).")
    last_err: Optional[Exception] = None

    for attempt in range(1, 6):
        try:
            response = OLLAMA_CLIENT.chat(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                format=AgentTurnOutput.model_json_schema(),
                options={"temperature": TEMPERATURE, "num_ctx": 4096, "num_predict": 160},
            )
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
    """Runs one multi-round game on topology `adj` and returns full Judge & agent-level metrics."""
    rng = random.Random(case_seed) if case_seed is not None else None
    clues, true_pairs = generate_case(murderer_id, rng=rng)
    memories: Dict[int, List[str]] = {i: [] for i in range(NUM_AGENTS)}
    latest_outputs: Dict[int, AgentTurnOutput] = {}
    round_transcripts: List[Dict[str, Any]] = []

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
            round_agent_records: List[Dict[str, Any]] = []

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

            results = list(agent_pool.map(_think, range(NUM_AGENTS)))

            for agent_id, out in results:
                latest_outputs[agent_id] = out
                round_messages[agent_id] = out.message_to_neighbors
                if r >= MIN_ROUNDS and out.ready and len(out.known_alibis) >= MIN_ALIBIS_TO_READY:
                    ready_count += 1

                role_tag = "MURDERER" if agent_id == murderer_id else "Detective"
                neighbors = [int(n) for n in range(NUM_AGENTS) if adj[agent_id, n] == 1]

                round_agent_records.append(
                    {
                        "agent_id": int(agent_id),
                        "role": role_tag.lower(),
                        "neighbors": neighbors,
                        "message_to_neighbors": out.message_to_neighbors,
                        "known_alibis": list(out.known_alibis),
                        "contradictions": list(out.contradictions),
                        "accuse": int(out.accuse),
                        "ready": bool(out.ready),
                    }
                )

                if verbose:
                    log_progress(
                        f"[P{agent_id} | {role_tag}] -> Neighbors {neighbors}\n"
                        f"   Said:    \"{out.message_to_neighbors}\"\n"
                        f"   Alibis:  {out.known_alibis}\n"
                        f"   Clashes: {out.contradictions}\n"
                        f"   Accuse:  P{out.accuse} | Ready: {out.ready}",
                        flush=True,
                    )

            round_transcripts.append(
                {
                    "round": int(r),
                    "ready_count": int(ready_count),
                    "agents": round_agent_records,
                }
            )

            for receiver in range(NUM_AGENTS):
                neighbors = [n for n in range(NUM_AGENTS) if adj[receiver, n] == 1]
                for sender in neighbors:
                    memories[receiver].append(
                        f"[Round {r} from Player {sender}]: {round_messages[sender]}"
                    )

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
    detective_clue_recall: Dict[str, float] = {}
    for d in detectives:
        alibi_text = " ".join(latest_outputs[d].known_alibis).lower()
        found = sum(
            1 for (a, b) in true_pairs if str(a) in alibi_text and str(b) in alibi_text
        )
        frac = float(found / len(true_pairs))
        clue_scores.append(frac)
        detective_clue_recall[str(d)] = frac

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
        "detective_clue_recall": detective_clue_recall,
        "clue_recall_fraction": avg_clue_fraction,
        "clue_score": float(avg_clue_score),
        "time_penalty": float(time_penalty),
        "total_fitness": total_fitness,
        "round_transcripts": round_transcripts,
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
        "edge_count": count_edges(adj),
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
    next_population_records: List[Dict[str, Any]],
    history: List[Dict[str, Any]],
    best_eval: Dict[str, Any],
    elapsed_sec: float,
    winner_replay: Optional[Dict[str, Any]] = None,
) -> None:
    """Atomically saves complete evolutionary archive, lineage, transcripts, and resume state to JSON."""
    path = _seed_log_path(seed)
    tmp_path = path + ".tmp"
    payload = {
        "seed": seed,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(elapsed_sec, 2),
        "runtime_env": get_runtime_env(),
        "config": get_experiment_config(),
        "completed_gen": completed_gen,
        "baseline": baseline_eval,
        "overall_best": best_eval,
        "winner_replay": winner_replay,
        "history": history,
        "next_population": [rec["adj"].tolist() for rec in next_population_records],
        "next_population_records": [
            {
                "adj_matrix": rec["adj"].tolist(),
                "lineage": rec["lineage"],
            }
            for rec in next_population_records
        ],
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

    baseline_adj = create_baseline_adj()
    ckpt = load_seed_log(seed)

    if ckpt is not None:
        start_gen = ckpt["completed_gen"] + 1
        baseline_eval = ckpt["baseline"]
        best_eval = ckpt["overall_best"]
        if "next_population_records" in ckpt:
            population_records = [
                {
                    "adj": np.array(rec["adj_matrix"], dtype=int),
                    "lineage": rec["lineage"],
                }
                for rec in ckpt["next_population_records"]
            ]
        else:
            population_records = [
                {
                    "adj": np.array(mat, dtype=int),
                    "lineage": {"origin": "resumed_checkpoint"},
                }
                for mat in ckpt["next_population"]
            ]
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

        # 1. Evaluate Fixed Baseline
        baseline_eval = evaluate_network(baseline_adj, eval_murderers)
        baseline_eval["lineage"] = {
            "origin": "baseline",
            "baseline_topology": BASELINE_TOPOLOGY,
            "mutation_steps": [],
        }
        log_progress(
            f"[Seed {seed}] Baseline ({BASELINE_TOPOLOGY}, E={count_edges(baseline_adj)}) Fitness: "
            f"{baseline_eval['mean_fitness']:.2f} (Catch rate: {baseline_eval['catch_rate']:.0%})",
            flush=True,
        )

        # 2. Initialize Population via Valid Mutations of the Baseline
        population_records = [
            {
                "adj": baseline_adj.copy(),
                "lineage": {
                    "origin": "baseline_seed",
                    "parent_gen": 0,
                    "parent_candidate_idx": None,
                    "mutation_steps": [],
                },
            }
        ]
        while len(population_records) < pop_size:
            mutated, steps_log = mutate_topology(
                baseline_adj, min_steps=2, max_steps=max(2, MUTATION_MAX_STEPS)
            )
            population_records.append(
                {
                    "adj": mutated,
                    "lineage": {
                        "origin": "initial_mutation",
                        "parent_gen": 0,
                        "parent_candidate_idx": None,
                        "mutation_steps": steps_log,
                    },
                }
            )

        best_eval = copy.deepcopy(baseline_eval)
        save_seed_log(
            seed,
            0,
            baseline_eval,
            population_records,
            history,
            best_eval,
            prior_elapsed + (time.time() - run_start_time),
        )

    # 3. Evolve Topologies
    for gen in range(start_gen, generations + 1):
        gen_start_time = time.time()
        evaluated_pop: List[Dict[str, Any]] = []

        for idx, rec in enumerate(population_records):
            net_eval = evaluate_network(rec["adj"], eval_murderers)
            net_eval["candidate_idx"] = idx
            net_eval["lineage"] = rec["lineage"]
            evaluated_pop.append(net_eval)
            log_progress(
                f"  [Seed {seed} | Gen {gen:02d}] Candidate {idx + 1}/{len(population_records)} (E={net_eval['edge_count']}) "
                f"-> Fitness: {net_eval['mean_fitness']:.2f} (Catch: {net_eval['catch_rate']:.0%})"
            )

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

        next_population_records: List[Dict[str, Any]] = [
            {
                "adj": np.array(evaluated_pop[i]["adj_matrix"], dtype=int),
                "lineage": {
                    "origin": "elite",
                    "parent_gen": gen,
                    "parent_candidate_idx": evaluated_pop[i]["candidate_idx"],
                    "mutation_steps": [],
                },
            }
            for i in range(elitism_count)
        ]

        while len(next_population_records) < pop_size:
            c1, c2 = random.sample(evaluated_pop, 2)
            if c1["mean_fitness"] >= c2["mean_fitness"]:
                winner, loser = c1, c2
            else:
                winner, loser = c2, c1
            child, steps_log = mutate_topology(np.array(winner["adj_matrix"], dtype=int))
            next_population_records.append(
                {
                    "adj": child,
                    "lineage": {
                        "origin": "tournament_mutation",
                        "parent_gen": gen,
                        "parent_candidate_idx": winner["candidate_idx"],
                        "tournament_opponent_idx": loser["candidate_idx"],
                        "mutation_steps": steps_log,
                    },
                }
            )

        population_records = next_population_records
        total_elapsed = prior_elapsed + (time.time() - run_start_time)
        save_seed_log(seed, gen, baseline_eval, population_records, history, best_eval, total_elapsed)

    best_net = np.array(best_eval["adj_matrix"], dtype=int)
    log_progress(f"\n[Seed {seed}] Evolution Complete. Best Evolved Adjacency Matrix:", flush=True)
    log_progress(best_net, flush=True)

    winner_replay_record: Optional[Dict[str, Any]] = None
    if replay_winner:
        replay_seed = random.randint(0, 10**9)
        log_progress(
            f"\n[Seed {seed}] Replaying Best Evolved Network (case_seed={replay_seed}) with Full Transcript:",
            flush=True,
        )
        winner_replay_record = run_episode(
            best_net, murderer_id=EVAL_MURDERERS[0], verbose=True, case_seed=replay_seed
        )
        total_elapsed = prior_elapsed + (time.time() - run_start_time)
        save_seed_log(
            seed,
            generations,
            baseline_eval,
            population_records,
            history,
            best_eval,
            total_elapsed,
            winner_replay=winner_replay_record,
        )

    return {
        "seed": seed,
        "elapsed_sec": round(prior_elapsed + (time.time() - run_start_time), 2),
        "baseline": baseline_eval,
        "overall_best": best_eval,
        "winner_replay": winner_replay_record,
        "log_file": _seed_log_path(seed),
    }


if __name__ == "__main__":
    if RUN_MODE == "single_debug":
        random.seed(EXPERIMENT_SEEDS[0])
        np.random.seed(EXPERIMENT_SEEDS[0])
        base_net = create_baseline_adj()
        debug_seed = random.randint(0, 10**9)
        ep_result = run_episode(
            base_net, murderer_id=DEBUG_MURDERER_ID, verbose=True, case_seed=debug_seed
        )

        os.makedirs(RESULTS_DIR, exist_ok=True)
        debug_path = os.path.join(RESULTS_DIR, f"debug_m{DEBUG_MURDERER_ID}.json")
        with open(debug_path, "w") as f:
            json.dump(
                {
                    "runtime_env": get_runtime_env(),
                    "config": get_experiment_config(),
                    "episode": ep_result,
                },
                f,
                indent=2,
            )
        log_progress(f"Saved debug episode log to {debug_path}", flush=True)

    elif RUN_MODE == "evolution":
        suite_start = time.time()
        seed_summaries = []

        for s in EXPERIMENT_SEEDS:
            log_progress(f"\n================ STARTING RUN (SEED {s}) ================", flush=True)
            summary = run_evolution(seed=s)
            seed_summaries.append(summary)

        os.makedirs(RESULTS_DIR, exist_ok=True)
        summary_filename = (
            f"summary_seed_{EXPERIMENT_SEEDS[0]}.json"
            if len(EXPERIMENT_SEEDS) == 1
            else "summary_all_seeds.json"
        )
        master_summary_path = os.path.join(RESULTS_DIR, summary_filename)
        master_payload = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_suite_elapsed_sec": round(time.time() - suite_start, 2),
            "runtime_env": get_runtime_env(),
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

        log_progress("\n================ FINAL SUMMARY ================", flush=True)
        for row in master_payload["seeds"]:
            log_progress(
                f"Seed {row['seed']}: Baseline = {row['baseline_fitness']:.2f} ({row['baseline_catch_rate']:.0%}) | "
                f"Best Evolved = {row['best_evolved_fitness']:.2f} ({row['best_evolved_catch_rate']:.0%}) | "
                f"Diff: {row['fitness_gain']:+.2f}",
                flush=True,
            )
        log_progress(f"\nSummary saved to {master_summary_path}", flush=True)