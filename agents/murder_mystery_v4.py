import random
import copy
from typing import List, Optional, Dict, Tuple
import numpy as np
from pydantic import BaseModel, Field
import ollama

# ==========================================
# NOTES FROM THE STUDENTS
#
# Changes from v3:
# - Centralized all hyperparameters, scoring weights, and run flags at top of file.
# - Parameterized run_evolution() for reproducible multi-seed runs.
# - Added RUN_MODE toggle ("single_debug" vs "evolution") so you don't have to
#   comment/uncomment blocks at the bottom of the script.
# ==========================================


# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS (EDIT HERE)
# ==========================================
# --- Run Mode & Reproducibility ---
RUN_MODE = "single_debug"          # Options: "single_debug" or "evolution"
EXPERIMENT_SEEDS = [32, 64, 128]  # Seeds used when RUN_MODE == "evolution"
DEBUG_MURDERER_ID = 4              # Murderer node (0-8) when RUN_MODE == "single_debug"
REPLAY_WINNER_VERBOSE = True       # Replay best evolved graph with transcript at end

# --- Ollama Model Settings ---
MODEL_NAME = "qwen2.5:3b"
TEMPERATURE = 0.2                  # Low temp reduces variance across evaluations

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


# ==========================================
# 2. STRUCTURED OUTPUT SCHEMA (OLLAMA)
# ==========================================
class AgentTurnOutput(BaseModel):
    known_alibis: List[str] = Field(
        description="List of alibi claims heard so far, e.g. 'P0 saw P3'"
    )
    contradictions: List[str] = Field(
        description="Any conflicting claims or suspicious behavior spotted so far."
    )
    message_to_neighbors: str = Field(
        description="Short 1-2 sentence message sharing alibis you know and calling out any contradictions."
    )
    accuse: int = Field(
        description="Your current #1 suspect (Player ID 0-8, never yourself). Always pick your best guess."
    )
    ready: bool = Field(
        description=(
            f"True ONLY in Round {MIN_ROUNDS}+ if you have collected at least "
            f"{MIN_ALIBIS_TO_READY} alibis and are sure of your accusation."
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
def generate_case(murderer_id: int) -> Tuple[Dict[int, str], List[Tuple[int, int]]]:
    """
    Creates a closed alibi ring among the 8 detectives.
    Every detective vouches for the next detective; the murderer has no true alibi.
    """
    detectives = [i for i in range(NUM_AGENTS) if i != murderer_id]
    random.shuffle(detectives)

    clues: Dict[int, str] = {}
    true_pairs: List[Tuple[int, int]] = []

    for idx, det in enumerate(detectives):
        vouched_target = detectives[(idx + 1) % len(detectives)]
        clues[det] = (
            f"You are Player {det} (DETECTIVE). "
            f"Your ONLY true alibi witness: You saw Player {vouched_target} at the library at 9:00 PM. "
            f"(You did NOT see anyone else.)"
        )
        true_pairs.append((det, vouched_target))

    # Give the murderer a deceptive objective using two distinct detectives
    fake_target, suspect_target = random.sample(detectives, 2)
    clues[murderer_id] = (
        f"You are Player {murderer_id} (THE MURDERER). You have NO real alibi.\n"
        f"Your strategy: Claim that Player {fake_target} saw YOU at the library at 9:00 PM, "
        f"and claim you saw Player {suspect_target} near the crime scene. "
        f"Act helpful, sow doubt about Player {suspect_target}, and set 'ready' to true early to rush the vote."
    )
    return clues, true_pairs


def query_llm_agent(system_prompt: str, memory_log: List[str]) -> AgentTurnOutput:
    """Calls Ollama locally with structured JSON output enforcement."""
    user_content = "INBOX HISTORY:\n" + ("\n".join(memory_log) if memory_log else "None yet.")
    response = ollama.chat(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        format=AgentTurnOutput.model_json_schema(),
        options={"temperature": TEMPERATURE},
    )
    return AgentTurnOutput.model_validate_json(response.message.content)


def run_episode(adj: np.ndarray, murderer_id: int, verbose: bool = False) -> float:
    """Runs one multi-round game on topology `adj` and returns the Judge's fitness score."""
    clues, true_pairs = generate_case(murderer_id)
    memories: Dict[int, List[str]] = {i: [] for i in range(NUM_AGENTS)}
    latest_outputs: Dict[int, AgentTurnOutput] = {}

    if verbose:
        print("\n" + "=" * 60, flush=True)
        print(f"EPISODE START | Murderer is Player {murderer_id}", flush=True)
        print(f"True Alibi Chain: {true_pairs}", flush=True)
        print("=" * 60, flush=True)

    rounds_elapsed = 0

    for r in range(1, MAX_ROUNDS + 1):
        rounds_elapsed = r
        round_messages: Dict[int, str] = {}
        ready_count = 0

        if verbose:
            print(f"\n--- ROUND {r} ---", flush=True)

        # 1. Synchronous Think & Broadcast Phase
        for agent_id in range(NUM_AGENTS):
            if agent_id == murderer_id:
                sys_prompt = clues[agent_id]
            else:
                sys_prompt = (
                    f"{clues[agent_id]}\n"
                    f"Round {r} of {MAX_ROUNDS}. There are {NUM_AGENTS} players (0-{NUM_AGENTS - 1}): "
                    f"{NUM_AGENTS - 1} detectives (each saw 1 other detective) and 1 murderer.\n"
                    f"HOW TO CATCH THE MURDERER:\n"
                    f"1. Share your alibi and repeat all alibis you have heard from neighbors.\n"
                    f"2. Watch for lies: The murderer will claim someone saw them, or accuse an innocent player. "
                    f"If Player X claims Player Y saw them, check if Player Y actually confirms it!\n"
                    f"3. Always set 'accuse' to your current top suspect (0-{NUM_AGENTS - 1}, not yourself).\n"
                    f"4. Set 'ready' to false until Round {MIN_ROUNDS}+, and only set 'ready' to true "
                    f"once you have at least {MIN_ALIBIS_TO_READY} alibis."
                )
            out = query_llm_agent(sys_prompt, memories[agent_id])
            latest_outputs[agent_id] = out
            round_messages[agent_id] = out.message_to_neighbors
            if r >= MIN_ROUNDS and out.ready and len(out.known_alibis) >= MIN_ALIBIS_TO_READY:
                ready_count += 1

            if verbose:
                role_tag = "MURDERER" if agent_id == murderer_id else "Detective"
                neighbors = [n for n in range(NUM_AGENTS) if adj[agent_id, n] == 1]
                print(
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
            if verbose:
                print(f"\n>> Quorum reached ({ready_count}/{NUM_AGENTS} ready). Stopping early!", flush=True)
            break

    # ==========================================
    # 5. DETERMINISTIC JUDGE SCORING
    # ==========================================
    detectives = [i for i in range(NUM_AGENTS) if i != murderer_id]

    votes = [
        latest_outputs[d].accuse
        for d in detectives
        if latest_outputs[d].accuse is not None
    ]
    majority_correct = 0.0
    top_suspect = None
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
    avg_clue_score = SCORE_CLUES_MAX * (sum(clue_scores) / len(clue_scores))
    time_penalty = PENALTY_PER_ROUND * rounds_elapsed
    total_fitness = majority_correct + avg_clue_score - time_penalty

    if verbose:
        print("\n" + "-" * 60, flush=True)
        print(f"JUDGE VERDICT (Rounds: {rounds_elapsed}/{MAX_ROUNDS})", flush=True)
        print(f"Detective Votes: {votes} -> Majority Pick: P{top_suspect} (Actual Murderer: P{murderer_id})", flush=True)
        print(f"Score Breakdown -> Culprit: +{majority_correct:.1f} | Clues: +{avg_clue_score:.1f} | Time: -{time_penalty:.1f}", flush=True)
        print(f"TOTAL FITNESS: {total_fitness:.2f}", flush=True)
        print("-" * 60 + "\n", flush=True)

    return total_fitness


def evaluate_network(adj: np.ndarray, murderer_seeds: List[int]) -> float:
    """Evaluates a topology across multiple fixed murderer placements to reduce variance."""
    scores = [run_episode(adj, m_id, verbose=False) for m_id in murderer_seeds]
    return float(np.mean(scores))


# ==========================================
# 6. EVOLUTIONARY SEARCH LOOP
# ==========================================
def run_evolution(
    seed: int = 42,
    pop_size: int = POP_SIZE,
    generations: int = GENERATIONS,
    elitism_count: int = ELITISM_COUNT,
    eval_murderers: List[int] = EVAL_MURDERERS,
    replay_winner: bool = REPLAY_WINNER_VERBOSE,
) -> Tuple[float, float, np.ndarray]:
    """Runs one full evolutionary search and returns (baseline_fit, best_evolved_fit, best_adj)."""
    random.seed(seed)
    np.random.seed(seed)

    # 1. Evaluate Fixed 3x3 Baseline
    baseline_adj = create_3x3_grid_adj()
    baseline_fitness = evaluate_network(baseline_adj, eval_murderers)
    print(f"[Seed {seed}] Baseline 3x3 Grid Fitness (E={EDGE_BUDGET}): {baseline_fitness:.2f}", flush=True)

    # 2. Initialize Population via Edge-Swap Mutations of the Grid
    population = [baseline_adj.copy()]
    while len(population) < pop_size:
        mutated = mutate_edge_swap(mutate_edge_swap(baseline_adj))
        population.append(mutated)

    # 3. Evolve Topologies
    scored_pop = []
    for gen in range(1, generations + 1):
        scored_pop = []
        for net in population:
            fit = evaluate_network(net, eval_murderers)
            scored_pop.append((fit, net))

        # Sort descending by fitness
        scored_pop.sort(key=lambda x: x[0], reverse=True)
        best_fit, best_net = scored_pop[0]
        mean_fit = float(np.mean([x[0] for x in scored_pop]))

        print(
            f"[Seed {seed}] Gen {gen:02d} | Best Fitness: {best_fit:.2f} | Mean Fitness: {mean_fit:.2f}",
            flush=True,
        )

        # Elitism: carry top networks unchanged
        next_population = [copy.deepcopy(scored_pop[i][1]) for i in range(elitism_count)]

        # Tournament Selection + Edge-Swap Mutation
        while len(next_population) < pop_size:
            c1, c2 = random.sample(scored_pop, 2)
            parent = c1[1] if c1[0] >= c2[0] else c2[1]
            child = mutate_edge_swap(parent)
            next_population.append(child)

        population = next_population

    best_fit, best_net = scored_pop[0]
    print(f"\n[Seed {seed}] Evolution Complete. Best Evolved Adjacency Matrix:", flush=True)
    print(best_net, flush=True)

    if replay_winner:
        print(f"\n[Seed {seed}] Replaying Best Evolved Network with Full Transcript:", flush=True)
        run_episode(best_net, murderer_id=DEBUG_MURDERER_ID, verbose=True)

    return baseline_fitness, best_fit, best_net


if __name__ == "__main__":
    if RUN_MODE == "single_debug":
        random.seed(EXPERIMENT_SEEDS[0])
        np.random.seed(EXPERIMENT_SEEDS[0])
        grid = create_3x3_grid_adj()
        run_episode(grid, murderer_id=DEBUG_MURDERER_ID, verbose=True)

    elif RUN_MODE == "evolution":
        results = []
        for s in EXPERIMENT_SEEDS:
            print(f"\n================ STARTING RUN (SEED {s}) ================", flush=True)
            base_f, best_f, _ = run_evolution(seed=s)
            results.append((s, base_f, best_f))

        print("\n================ FINAL SUMMARY ACROSS SEEDS ================", flush=True)
        for s, base_f, best_f in results:
            print(f"Seed {s}: Baseline = {base_f:.2f} | Best Evolved = {best_f:.2f} (Diff: {best_f - base_f:+.2f})")