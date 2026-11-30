import os
import sys
import json
import time
import random
import copy
import platform
from collections import Counter
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Dict, Tuple, Any
import numpy as np
from pydantic import BaseModel, Field
import ollama

# ==========================================
# NOTES FROM THE STUDENTS
#
# Difference from v7:

# Summary of What Changed
# DISTANCE_MAXIMIZED_ALIBIS = False (Toggleable): Defaults to standard random 
# alibi cycles so you can establish a baseline first, and flip to True to generate the 
# hardest possible alibi ring on adj (maximizing shortest-path hop distances between each 
#                                     witness and the detective they saw).

# Deterministic Alibi & Contradiction Ledger (Zero LLM Hallucinations): Python tracks 
# each agent's verified alibis, relays them strictly along graph edges each round, and 
# automatically flags whenever the murderer's fabricated alibi ("P<fake> saw P<murderer>") '
# 'clashes with fake_target's actual observation once both reach the same detective. The LLM 
# now outputs only message_to_neighbors and accuse—keeping qwen2.5:3b fast, focused on social 
# deduction, and grounded in what the network actually routed.

# Fixed-Round Evaluation (MAX_ROUNDS = 4, No Early Stopping): Removed QUORUM_READY / ready 
# early-stopping so every episode runs all MAX_ROUNDS exhaustively and tests whether the 
# network topology can propagate the full alibi ring within the round budget.

# Unbiased Scoring & Smooth Evolutionary Gradient:

# Strict Plurality Conviction: Ties now award 0 conviction points instead of favoring the 
# lowest player ID.

# Continuous Vote-Share Bonus: Fitness combines SCORE_CULPRIT_CORRECT (50.0 for strict 
# plurality conviction), SCORE_VOTE_SHARE_MAX (20.0 * fraction_of_detectives_accusing_murderer), 
# and SCORE_CLUES_MAX (30.0 * fraction_of_true_alibis_routed_to_detectives), giving evolution 
# a smooth gradient even before majority consensus is achieved.

# Ollama Client & Context Tuning: Uses a shared ollama.Client(timeout=300.0) and num_ctx=4096 
# (passed via /api/chat options) so 9 parallel agent threads never hit the 120s timeout or 
# truncate prompts.



# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS (EDIT HERE)
# ==========================================
# --- Run Mode & Reproducibility ---
RUN_MODE = "single_debug"             # Options: "single_debug" or "evolution"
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
OLLAMA_TIMEOUT = 300.0             # Client timeout in seconds (prevents 120s queue timeouts)
NUM_CTX = 4096                     # Context window per agent slot
NUM_PREDICT = 512                  # Max output tokens per agent turn
PARALLEL_EPISODES = False          # Keep 9 concurrent agents/round (match OLLAMA_NUM_PARALLEL=9)

# --- Network & Simulation Budget (Shared by Baseline & Evolved) ---
NUM_AGENTS = 9
BASELINE_TOPOLOGY = "snake"        # Options: "snake" (bad high-diameter start) or "grid" (3x3 lattice)
MIN_EDGE = NUM_AGENTS - 1          # 8 edges minimum required for a connected 9-node graph
EDGE_BUDGET = 12                   # Maximum allowed undirected edges (set 8..36; e.g., 10 or 12)
MIN_MURDERER_DEG = 2               # Minimum degree required for every node in EVAL_MURDERERS

# --- Game Mechanics & Alibi Placement ---
MAX_ROUNDS = 4                     # Exhaustive fixed rounds per episode (no early stopping)
DISTANCE_MAXIMIZED_ALIBIS = False  # False = random alibi ring (baseline); True = max hop-distance alibis

# --- Judge Scoring Weights ---
SCORE_CULPRIT_CORRECT = 50.0       # Points if detective strict plurality accuses true murderer (ties = 0)
SCORE_VOTE_SHARE_MAX = 20.0        # Smooth partial credit proportional to detective votes on murderer
SCORE_CLUES_MAX = 30.0             # Points for verified true alibis routed to detectives via network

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
    try:
        EXPERIMENT_SEEDS = [int(sys.argv[1])]
    except ValueError:
        pass

PROGRESS_LOG_FILE = (
    f"progress_seed_{EXPERIMENT_SEEDS[0]}.log"
    if len(EXPERIMENT_SEEDS) == 1
    else "progress.log"
)

OLLAMA_CLIENT = ollama.Client(timeout=OLLAMA_TIMEOUT)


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
        "ollama_timeout": OLLAMA_TIMEOUT,
        "num_ctx": NUM_CTX,
        "num_predict": NUM_PREDICT,
        "parallel_episodes": PARALLEL_EPISODES,
        "num_agents": NUM_AGENTS,
        "baseline_topology": BASELINE_TOPOLOGY,
        "min_edge": MIN_EDGE,
        "edge_budget": EDGE_BUDGET,
        "min_murderer_deg": MIN_MURDERER_DEG,
        "max_rounds": MAX_ROUNDS,
        "distance_maximized_alibis": DISTANCE_MAXIMIZED_ALIBIS,
        "score_culprit_correct": SCORE_CULPRIT_CORRECT,
        "score_vote_share_max": SCORE_VOTE_SHARE_MAX,
        "score_clues_max": SCORE_CLUES_MAX,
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
    reasoning: str = Field(
        min_length=120,
        description=(
            "First, restate your own observation exactly. "
            "Then compare every ledger claim against it. "
            "A claim that contradicts your own observation is false. "
            "Write a concrete step-by-step analysis using only public claims and "
            "your own observation. Do not repeat these instructions. For each "
            "contradiction, state the claims, identify the unsupported claim, "
            "identify the player whose alibi it supported, and explain why that "
            "player is suspicious. Do not use hidden information. "
            "Then decide which player is least consistent with the evidence "
            "and accuse that player."
            "If a contradiction identifies a murderer suspect, accuse that player "
            "unless another player is more suspicious."
        ),
    )
    message_to_neighbors: str = Field(min_length=15)
    accuse: int = Field(
        ge=-1,
        le=NUM_AGENTS - 1,
        description=(
            "The accused player ID, or -1 if there is not enough evidence "
            "to make a confident accusation."
        ),
    )


# ==========================================
# 3. GRAPH & TOPOLOGY UTILITIES
# ==========================================
def count_edges(adj: np.ndarray) -> int:
    return int(np.sum(adj)) // 2


def compute_shortest_paths(adj: np.ndarray) -> np.ndarray:
    """Computes all-pairs shortest path hop distances via BFS."""
    dist = np.full((NUM_AGENTS, NUM_AGENTS), NUM_AGENTS + 1, dtype=int)
    for src in range(NUM_AGENTS):
        dist[src, src] = 0
        queue = [src]
        while queue:
            curr = queue.pop(0)
            for nxt in range(NUM_AGENTS):
                if adj[curr, nxt] == 1 and dist[src, nxt] > dist[src, curr] + 1:
                    dist[src, nxt] = dist[src, curr] + 1
                    queue.append(nxt)
    return dist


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
# 4. CASE GENERATION & SYMBOLIC ALIBI LEDGER
# ==========================================
def generate_case(
    adj: np.ndarray,
    murderer_id: int,
    rng: Optional[random.Random] = None,
    distance_maximized: bool = DISTANCE_MAXIMIZED_ALIBIS,
) -> Tuple[List[Tuple[int, int]], Tuple[int, int], int, float]:
    """
    Creates a closed alibi ring among the 8 detectives plus the murderer's fabricated claim.
    - If `distance_maximized=False`: uniformly random Hamiltonian cycle among detectives.
    - If `distance_maximized=True`: picks the cycle maximizing total hop distance on `adj`
      so witnesses and vouched detectives start as far apart as possible.
    Returns: (true_pairs, fake_alibi_pair, framed_suspect, mean_alibi_hop_distance)
    """
    r = rng if rng is not None else random
    detectives = [i for i in range(NUM_AGENTS) if i != murderer_id]
    dist_mat = compute_shortest_paths(adj)

    best_order = list(detectives)
    r.shuffle(best_order)

    if distance_maximized:
        best_score = -1
        # Sample 200 random cycles and keep the highest-hop-distance alibi ring
        for _ in range(200):
            cand = list(detectives)
            r.shuffle(cand)
            hop_sum = sum(
                int(dist_mat[cand[idx], cand[(idx + 1) % len(cand)]])
                for idx in range(len(cand))
            )
            if hop_sum > best_score:
                best_score = hop_sum
                best_order = cand

    true_pairs: List[Tuple[int, int]] = []
    hop_distances: List[int] = []
    for idx, det in enumerate(best_order):
        vouched_target = best_order[(idx + 1) % len(best_order)]
        true_pairs.append((det, vouched_target))
        hop_distances.append(int(dist_mat[det, vouched_target]))

    # Murderer picks two distinct detectives: one to falsely claim as witness, one to frame
    fake_witness, framed_suspect = r.sample(detectives, 2)
    fake_alibi_pair = (fake_witness, murderer_id)
    mean_hop_dist = float(np.mean(hop_distances))

    return true_pairs, fake_alibi_pair, framed_suspect, mean_hop_dist


def compute_ledger_contradictions(
    known_claims: set[Tuple[int, int]],
    framed_accusations: Dict[int, int],
) -> List[str]:
    """
    Deterministically derives contradictions from the claims that have
    actually reached this agent through the network so far.

    Important:
    - A claim is not automatically a fact.
    - The function must not reveal which claim was fabricated or who made it.
    - It should identify conflicting claims and ask the agent to infer which
      player benefits from an unsupported claim.
    """

    clashes: List[str] = []

    # Group claims by the alleged witness: witness -> list of alleged targets.
    by_witness: Dict[int, List[int]] = {}

    # Group claims by the alleged target: target -> list of alleged witnesses.
    by_target: Dict[int, List[int]] = {}

    for witness, target in sorted(known_claims):
        by_witness.setdefault(witness, []).append(target)
        by_target.setdefault(target, []).append(witness)

    # 1. A witness cannot have seen two different people at the library.
    for witness, targets in sorted(by_witness.items()):
        if len(targets) <= 1:
            continue

        claim_lines = []
        for target in targets:
            claim_lines.append(
                f"- Claim: Player {witness} saw Player {target} at the library."
            )

        clashes.append(
            "CONFLICTING WITNESS CLAIM:\n"
            f"Player {witness} cannot have seen more than one person at the "
            "library at 9:00 PM.\n"
            + "\n".join(claim_lines)
            + "\n\nThe alleged witness is not automatically the liar.\n"
            "A library claim that Player W saw Player T supports Player T's alibi.\n"
            "If one claim is unsupported, the player whose alibi it supported "
            "benefits from its removal.\n\n"
            "REQUIRED ANALYSIS:\n"
            "1. State the conflicting claims.\n"
            "2. Do not conclude that the alleged witness is suspicious merely because "
            "the witness appears in two conflicting claims.\n"
            "3. Determine which alleged target's alibi is better supported by other "
            "available claims and your own observation.\n"
            "4. The alleged target whose alibi is supported by the unsupported claim "
            "benefits from that claim being false.\n"
            "5. Identify that benefiting target as suspicious, not the witness.\n"
            "6. Do not accuse the witness solely because their name appears in this contradiction."
        )

    # 2. Two different witnesses cannot both have seen the same target,
    #    because every detective saw exactly one other detective.
    for target, witnesses in sorted(by_target.items()):
        if len(witnesses) <= 1:
            continue

        claim_lines = []
        for witness in witnesses:
            claim_lines.append(
                f"- Claim: Player {witness} saw Player {target} at the library."
            )

        clashes.append(
            "DUPLICATE ALIBI CLAIM:\n"
            f"Player {target} can only have been seen by one other detective "
            "at the library at 9:00 PM.\n"
            + "\n".join(claim_lines)
            + "\n\nREQUIRED ANALYSIS:\n"
            "1. State the conflicting claims.\n"
            "2. Decide which claim is better supported by the available evidence.\n"
            "3. Identify the player who benefits from the unsupported claim.\n"
            "4. Explain why that player is suspicious.\n"
            "5. Do not accuse a witness solely because their name appears in "
            "this contradiction."
        )

    # 3. A crime-scene claim conflicts with a library alibi claim.
    for accuser, suspect in sorted(framed_accusations.items()):
        supporting_alibis = [
            (witness, target)
            for witness, target in sorted(known_claims)
            if target == suspect
        ]

        if not supporting_alibis:
            continue

        alibi_lines = [
            f"- Player {witness} claims they saw Player {suspect} at the library."
            for witness, _ in supporting_alibis
        ]

        clashes.append(
            f"CRIME-SCENE / LIBRARY CONFLICT:\n"
            f"Player {accuser} made the crime-scene claim.\n"
            f"Player {accuser} claims that Player {suspect} was near the crime scene at 9:00 PM.\n"
            + "\n".join(alibi_lines)
            + "\n\nThese claims cannot both be true.\n\n"
            f"A library claim that Player W saw Player T supports Player T's alibi.\n"
            f"If the library claim is better supported, the crime-scene claim made by "
            f"Player {accuser} is unsupported.\n"
            f"In that case, Player {accuser} is the murderer suspect.\n"
            f"Accuse Player {accuser} unless another player is more suspicious.\n"
            f"Do not treat the library witness as suspicious merely because their claim "
            f"conflicts with the crime-scene claim."
        )

    return clashes


# ==========================================
# 5. LLM AGENT QUERY & EPISODE SIMULATION
# ==========================================
def query_llm_agent(system_prompt: str, user_content: str, agent_id: int) -> AgentTurnOutput:
    """Calls Ollama locally with retries, extended timeout, and minimal structured JSON."""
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
                options={
                    "temperature": TEMPERATURE,
                    "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT,
                },
            )
            out = AgentTurnOutput.model_validate_json(response.message.content)
            out = AgentTurnOutput.model_validate_json(response.message.content)

            if out.accuse == agent_id:
                out.accuse = (agent_id + 1) % NUM_AGENTS

            if out.message_to_neighbors.strip().replace("-", "").replace(",", "").replace(" ", "").isdigit():
                out.message_to_neighbors = "I have no new information to share."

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
    """Runs an exhaustive MAX_ROUNDS game with deterministic network-routed alibi ledgers."""
    rng = random.Random(case_seed) if case_seed is not None else None
    true_pairs, fake_alibi_pair, framed_suspect, mean_hop_dist = generate_case(
        adj, murderer_id, rng=rng, distance_maximized=DISTANCE_MAXIMIZED_ALIBIS
    )
    true_pair_set = set(true_pairs)

    # Deterministic per-agent symbolic state propagated strictly along graph edges
    agent_claims: Dict[int, set[Tuple[int, int]]] = {i: set() for i in range(NUM_AGENTS)}
    agent_crime_claims: Dict[int, Dict[int, int]] = {i: {} for i in range(NUM_AGENTS)}

    own_true_obs: Dict[int, Tuple[int, int]] = {}
    for witness, target in true_pairs:
        own_true_obs[witness] = (witness, target)
        agent_claims[witness].add((witness, target))

    # Murderer starts with their fabricated alibi and fabricated crime-scene sighting
    agent_claims[murderer_id].add(fake_alibi_pair)
    agent_crime_claims[murderer_id][murderer_id] = framed_suspect

    chat_inbox: Dict[int, List[str]] = {i: [] for i in range(NUM_AGENTS)}
    latest_outputs: Dict[int, AgentTurnOutput] = {}
    round_transcripts: List[Dict[str, Any]] = []

    if verbose:
        log_progress("\n" + "=" * 60, flush=True)
        log_progress(
            f"EPISODE START | Murderer: P{murderer_id} | Mean Alibi Hop Dist: {mean_hop_dist:.2f}",
            flush=True,
        )
        log_progress(f"True Alibi Chain: {true_pairs}", flush=True)
        log_progress(
            f"Murderer Lie: Claims P{fake_alibi_pair[0]} saw P{murderer_id}; frames P{framed_suspect}",
            flush=True,
        )
        log_progress("=" * 60, flush=True)

    with ThreadPoolExecutor(max_workers=NUM_AGENTS) as agent_pool:
        for r in range(1, MAX_ROUNDS + 1):
            round_messages: Dict[int, str] = {}
            round_agent_records: List[Dict[str, Any]] = []
            round_clashes_map: Dict[int, List[str]] = {}

            if verbose:
                log_progress(f"\n--- ROUND {r}/{MAX_ROUNDS} ---", flush=True)

            def _think(
                agent_id: int,
                round_num: int = r,
            ) -> Tuple[int, AgentTurnOutput, List[str]]:
                clashes = compute_ledger_contradictions(
                    agent_claims[agent_id],
                    agent_crime_claims[agent_id],
                )

                ledger_lines = [
                f"- P{w} -> P{t} (library)"
                for w, t in sorted(agent_claims[agent_id])
            ]

                for accuser, suspect in sorted(agent_crime_claims[agent_id].items()):
                    ledger_lines.append(
                    f"- P{accuser} -> P{suspect} (crime scene)"
                )

                if agent_id == murderer_id:
                    fake_w, _ = fake_alibi_pair
                    sys_prompt = (
                        f"You are Player {murderer_id} (THE MURDERER) in a {NUM_AGENTS}-player deduction game "
                        f"(Players 0-{NUM_AGENTS - 1}).\n"
                        f"YOUR DECEPTION GOAL:\n"
                        f"- Convince neighbors that Player {fake_w} saw YOU (Player {murderer_id}) at the library, "
                        f"and that you saw Player {framed_suspect} near the crime scene.\n"
                        f"- Sound calm and analytical. Deflect suspicion onto Player {framed_suspect} or another detective.\n"
                        f"- 'accuse' MUST be an integer from 0 to {NUM_AGENTS - 1} and NEVER yourself (Player {murderer_id})."
                        f"- You MUST accuse Player {framed_suspect} every round.\n"
                        f"- Never accuse yourself (Player {murderer_id}).\n"
                        f"- Never set accuse to -1; you always have a suspect.\n"
                        f"- Never use 0 as a placeholder for 'no accusation'; Player 0 is a real player.\n"
                    )
                else:
                    w_self, t_self = own_true_obs[agent_id]
                    sys_prompt = (
                        f"You are Player {agent_id} (DETECTIVE) in a {NUM_AGENTS}-player deduction game "
                        f"(Players 0-{NUM_AGENTS - 1}: {NUM_AGENTS - 1} detectives and 1 murderer).\n"
                        f"GAME RULES:\n"
                        f"- Every detective saw EXACTLY ONE other detective at the library at 9:00 PM. "
                        f"Your personal observation: you saw Player {t_self} (and nobody else).\n"
                        f"- The murderer has NO real alibi and fabricates a false witness.\n"
                        f"- Review your NETWORK-ROUTED ALIBI CLAIMS and DETECTED CONTRADICTIONS carefully.\n"
                        f"- Ledger entries are claims received through the network, not automatically verified facts.\n"
                        f"- Your own observation is the only directly verified observation you have.\n"
                        f"- Accuse only when the available claims and contradictions support the accusation.\n"
                        f"- If no contradiction or strong evidence exists, choose the player most consistent "
                        f"with the available claims, but do not invent evidence.\n"
                        f"- Do not accuse a player merely because they appear in a claim.\n"
                        f"- Do not accuse your own observed target unless evidence specifically supports it.\n"
                        f"- Only discuss contradictions that appear in the DETECTED CONTRADICTIONS section.\n"
                        f"- If that section says 'None detected yet', do not claim that a contradiction exists.\n"
                        f"- Do not invent contradictions, observations, or accusations.\n"
                        f"- If you detect a contradiction, state clearly which claim you consider "
                        f"unsupported and which player you consider suspicious.\n"
                        f"- Your 'message_to_neighbors' must be consistent with your 'reasoning' "
                        f"and 'accuse' choice.\n"
                        f"- In 'message_to_neighbors', summarize the key alibis and contradictions you have received.\n"
                        f"- 'accuse' MUST be an integer from 0 to {NUM_AGENTS - 1} and NEVER yourself (Player {agent_id})."
                        f"- A library claim of the form 'Player W saw Player T' supports Player T's alibi.\n"
                        f"- If such a claim is unsupported, Player T benefits from its removal and may be suspicious.\n"
                        f"- The alleged witness W is not automatically the liar; determine which claim is unsupported.\n"
                        f"- In 'reasoning', do not repeat the REQUIRED ANALYSIS instructions.\n"
                        f"- Write a concrete analysis of the actual player IDs and claims.\n"
                        f"- If you decide not to accuse anyone, 'accuse' MUST be exactly -1.\n"
                        f"- Never use 0 as a placeholder for 'no accusation'; Player 0 is a real player.\n"
                        f"- If your 'message_to_neighbors' says that you are not accusing anyone, "
                        f"'accuse' MUST be -1.\n"
                    )

                if agent_id == murderer_id:
                    own_obs_line = (
                        "YOUR OWN VERIFIED OBSERVATION: You have NO real alibi. "
                        "You did not see anyone at the library."
                    )
                else:
                    own_obs_line = (
                        f"YOUR OWN VERIFIED OBSERVATION: You personally saw Player {t_self} "
                        "at the library at 9:00 PM. You did NOT see anyone else."
                    )

                user_content = (
                    f"ROUND {round_num} OF {MAX_ROUNDS}\n\n"
                    f"{own_obs_line}\n\n"
                    f"DETECTED CONTRADICTIONS\n"
                    f"You have {len(clashes)} contradiction(s).\n"
                    f"You MUST address every contradiction explicitly in 'reasoning' "
                    f"and 'message_to_neighbors'.\n\n"
                    + (
                        "\n\n".join(
                            f"CONTRADICTION {i}:\n{clash}"
                            for i, clash in enumerate(clashes, start=1)
                        )
                        if clashes
                        else "None detected yet."
                    )

                    + "\n\nNETWORK-ROUTED ALIBI CLAIMS\n"
                    f"Claims received via your graph connections so far. "
                    f"Some claims may be false.\n"
                    + "\n".join(ledger_lines)

                    + "\n\nRECENT NEIGHBOR MESSAGES\n"
                    + (
                        "\n".join(chat_inbox[agent_id][-12:])
                        if chat_inbox[agent_id]
                        else "None yet (Round 1)."
                    )
                    
                    + "\n\nFINAL CHECK\n"
                    + (
                        f"You listed {len(clashes)} contradiction(s) above.\n"
                        "Your 'reasoning' must analyze every listed contradiction.\n"
                        "Your 'message_to_neighbors' must mention every listed contradiction.\n"
                        "Do not write that no contradiction was detected when contradictions "
                        "are listed above.\n"
                        if clashes
                        else "No contradictions were listed above."
                    )
                )

                return (
                    agent_id,
                    query_llm_agent(sys_prompt, user_content, agent_id),
                    clashes,
                )

            results = list(agent_pool.map(_think, range(NUM_AGENTS)))

            for agent_id, out, clashes in results:
                latest_outputs[agent_id] = out
                round_messages[agent_id] = out.message_to_neighbors
                round_clashes_map[agent_id] = clashes

                role_tag = "MURDERER" if agent_id == murderer_id else "Detective"
                neighbors = [int(n) for n in range(NUM_AGENTS) if adj[agent_id, n] == 1]

                round_agent_records.append(
                    {
                        "agent_id": int(agent_id),
                        "role": role_tag.lower(),
                        "neighbors": neighbors,
                        "ledger_claims": [[int(w), int(t)] for (w, t) in sorted(agent_claims[agent_id])],
                        "detected_contradictions": list(clashes),
                        "reasoning": out.reasoning,
                        "message_to_neighbors": out.message_to_neighbors,
                        "accuse": int(out.accuse),
                    }
                )

                if verbose:
                    log_progress(
                        f"[P{agent_id} | {role_tag}] -> Neighbors {neighbors}\n"
                        f"   Ledger:  {sorted(agent_claims[agent_id])}\n"
                        f"   Clashes: {clashes}\n"
                        f"   Said:    \"{out.message_to_neighbors}\"\n"
                        f"   Accuse:  P{out.accuse}",
                        flush=True,
                    )

            round_transcripts.append(
                {
                    "round": int(r),
                    "agents": round_agent_records,
                }
            )

            # Propagate both chat messages and verified ledger facts strictly along graph edges
            next_claims = {i: set(agent_claims[i]) for i in range(NUM_AGENTS)}
            next_crime_claims = {i: dict(agent_crime_claims[i]) for i in range(NUM_AGENTS)}

            for receiver in range(NUM_AGENTS):
                neighbors = [n for n in range(NUM_AGENTS) if adj[receiver, n] == 1]
                for sender in neighbors:
                    chat_inbox[receiver].append(
                        f"[Round {r} from Player {sender}]: {round_messages[sender]}"
                    )
                    next_claims[receiver].update(agent_claims[sender])
                    next_crime_claims[receiver].update(agent_crime_claims[sender])

            agent_claims = next_claims
            agent_crime_claims = next_crime_claims

    # ==========================================
    # 6. UNBIASED DETERMINISTIC JUDGE SCORING
    # ==========================================
    detectives = [i for i in range(NUM_AGENTS) if i != murderer_id]

    votes = [
        latest_outputs[d].accuse
        for d in detectives
        if 0 <= latest_outputs[d].accuse < NUM_AGENTS
    ]

    # Strict plurality check: ties award 0 conviction points (no low-ID bias)
    vote_counts = Counter(votes)
    top_suspect: Optional[int] = None
    is_tie = False
    culprit_found = False

    if vote_counts:
        ranked = vote_counts.most_common()
        top_suspect, top_count = ranked[0]
        if len(ranked) > 1 and ranked[1][1] == top_count:
            is_tie = True
            culprit_found = False
        else:
            culprit_found = bool(top_suspect == murderer_id)

    majority_correct = SCORE_CULPRIT_CORRECT if culprit_found else 0.0
    murderer_votes = sum(1 for v in votes if v == murderer_id)
    vote_share_fraction = float(murderer_votes / len(detectives))
    vote_share_score = SCORE_VOTE_SHARE_MAX * vote_share_fraction
    
    # Per-vote score: +10 correct, 0 abstain, -10 wrong
    vote_scores = []
    for v in votes:
        if v == murderer_id:
            vote_scores.append(10.0)
        elif v == -1:
            vote_scores.append(0.0)
        else:
            vote_scores.append(-10.0)
    per_vote_score = float(sum(vote_scores))

    # Majority of ALL possible voters (8 detectives), not just those who voted
    total_detectives = len(detectives)  # = 8
    majority_threshold = total_detectives // 2 + 1  # = 5

    murderer_votes = sum(1 for v in votes if v == murderer_id)
    majority_bonus = 50.0 if murderer_votes >= majority_threshold else 0.0

    # Exact tuple matching of true alibi pairs routed to each detective
    clue_scores = []
    detective_clue_recall: Dict[str, float] = {}
    for d in detectives:
        routed_true = len(agent_claims[d].intersection(true_pair_set))
        frac = float(routed_true / len(true_pair_set))
        clue_scores.append(frac)
        detective_clue_recall[str(d)] = frac

    avg_clue_fraction = float(sum(clue_scores) / len(clue_scores))
    avg_clue_score = SCORE_CLUES_MAX * avg_clue_fraction
    total_fitness = float(majority_correct + vote_share_score + avg_clue_score + per_vote_score + majority_bonus)

    if verbose:
        log_progress("\n" + "-" * 60, flush=True)
        log_progress(f"JUDGE VERDICT (Fixed Rounds: {MAX_ROUNDS})", flush=True)
        tie_note = " (TIE -> NO CONVICTION)" if is_tie else ""
        log_progress(
            f"Detective Votes: {votes} -> Top Pick: P{top_suspect}{tie_note} "
            f"(Actual Murderer: P{murderer_id}, Votes on Murderer: {murderer_votes}/{len(detectives)})",
            flush=True,
        )
        log_progress(
            f"Score Breakdown -> Plurality: +{majority_correct:.1f} | "
            f"Vote Share: +{vote_share_score:.1f} | Alibi Routing: +{avg_clue_score:.1f}",
            flush=True,
        )
        log_progress(
            f"Score Breakdown -> "
            f"Plurality: {majority_correct:.1f} | "
            f"Majority Bonus: {majority_bonus:.1f} | "
            f"Per-Vote: {per_vote_score:.1f} | "
            f"Vote Share: {vote_share_score:.1f} | "
            f"Alibi Routing: {avg_clue_score:.1f}",
            flush=True,
        )

    return {
        "murderer_id": int(murderer_id),
        "case_seed": case_seed,
        "distance_maximized_alibis": DISTANCE_MAXIMIZED_ALIBIS,
        "mean_alibi_hop_distance": mean_hop_dist,
        "true_alibi_chain": [[int(a), int(b)] for a, b in true_pairs],
        "fake_alibi_pair": [int(fake_alibi_pair[0]), int(fake_alibi_pair[1])],
        "framed_suspect": int(framed_suspect),
        "rounds_elapsed": int(MAX_ROUNDS),
        "detective_votes": votes,
        "top_suspect": top_suspect,
        "is_tie": is_tie,
        "culprit_found": culprit_found,
        "culprit_score": float(majority_correct),
        "murderer_vote_share": vote_share_fraction,
        "vote_share_score": float(vote_share_score),
        "per_vote_score": per_vote_score,
        "majority_bonus": majority_bonus,
        "vote_scores": vote_scores,
        "detective_clue_recall": detective_clue_recall,
        "clue_recall_fraction": avg_clue_fraction,
        "clue_score": float(avg_clue_score),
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
    mean_vote_share = float(np.mean([ep["murderer_vote_share"] for ep in episodes]))
    mean_clue_recall = float(np.mean([ep["clue_recall_fraction"] for ep in episodes]))
    mean_alibi_hops = float(np.mean([ep["mean_alibi_hop_distance"] for ep in episodes]))

    return {
        "mean_fitness": mean_fitness,
        "catch_rate": catch_rate,
        "mean_vote_share": mean_vote_share,
        "mean_clue_recall": mean_clue_recall,
        "mean_alibi_hop_distance": mean_alibi_hops,
        "edge_count": count_edges(adj),
        "adj_matrix": adj.tolist(),
        "episodes": episodes,
    }


# ==========================================
# 7. STRUCTURED LOGGING & EVOLUTIONARY LOOP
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
            f"[Seed {seed}] Baseline ({BASELINE_TOPOLOGY}, E={count_edges(baseline_adj)}, "
            f"dist_max={DISTANCE_MAXIMIZED_ALIBIS}) Fitness: {baseline_eval['mean_fitness']:.2f} "
            f"(Catch: {baseline_eval['catch_rate']:.0%}, VoteShare: {baseline_eval['mean_vote_share']:.0%}, "
            f"Clues: {baseline_eval['mean_clue_recall']:.0%})",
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
                f"  [Seed {seed} | Gen {gen:02d}] Candidate {idx + 1}/{len(population_records)} "
                f"(E={net_eval['edge_count']}) -> Fitness: {net_eval['mean_fitness']:.2f} "
                f"(Catch: {net_eval['catch_rate']:.0%}, VoteShare: {net_eval['mean_vote_share']:.0%}, "
                f"Clues: {net_eval['mean_clue_recall']:.0%})"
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

