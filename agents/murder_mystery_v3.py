import random
import copy
from typing import List, Optional, Dict, Tuple
import numpy as np
from pydantic import BaseModel, Field
import ollama

# ==========================================
# NOTES FROM THE STUDENTS

# Changes from v2:

# Changed system prompts

# THE SUPPOSED PROBLEM WITH THIS ITERATION:

# The Murderer's Lie Clouds the Elimination Pool: Because Player $M$ claims "Player X saw me," 
# naive detectives add that fake pair to known_alibis. Now all 9 players appear vouched for 
# (unverified_players = []), so the rule "once unverified_players is down to 1 or 2" never 
# fires!No Final-Round Commitment: If they haven't reached consensus by MAX_ROUNDS, 
# leaving accuse = null gives the Judge zero votes to evaluate.


# ==========================================



# ==========================================
# 1. CONFIGURATION & HYPERPARAMETERS
# ==========================================
MODEL_NAME = "qwen2.5:3b"
NUM_AGENTS = 9
EDGE_BUDGET = 12       # Standard 3x3 orthogonal grid has 12 undirected edges
MAX_ROUNDS = 6         # Hard cap on communication rounds
QUORUM_READY = 7       # 7/9 supermajority triggers early stopping

# Evolutionary Algorithm Hyperparameters
POP_SIZE = 8
GENERATIONS = 10
ELITISM_COUNT = 2
EVAL_EPISODES = 3      # Average fitness over K random murderer placements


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
        description="True ONLY in Round 4+ if you have collected at least 6 alibis and are sure of your accusation."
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


def mutate_edge_swap(adj: np.ndarray) -> np.ndarray:
    """Removes 1 random edge and adds 1 random non-edge, keeping E=12 fixed."""
    for _ in range(50):  # Retry up to 50 times to guarantee a connected graph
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
        options={"temperature": 0.2},  # Low temp reduces noise across evaluations
    )
    return AgentTurnOutput.model_validate_json(response.message.content)


def run_episode(adj: np.ndarray, murderer_id: int, verbose: bool = False) -> float:
    """Runs one multi-round game on topology `adj` and returns the Judge's fitness score."""
    clues, true_pairs = generate_case(murderer_id)
    memories: Dict[int, List[str]] = {i: [] for i in range(NUM_AGENTS)}
    latest_outputs: Dict[int, AgentTurnOutput] = {}

    if verbose:
        print("\n" + "=" * 60)
        print(f"EPISODE START | Murderer is Player {murderer_id}")
        print(f"True Alibi Chain: {true_pairs}")
        print("=" * 60)

    rounds_elapsed = 0

    for r in range(1, MAX_ROUNDS + 1):
        rounds_elapsed = r
        round_messages: Dict[int, str] = {}
        ready_count = 0

        if verbose:
            print(f"\n--- ROUND {r} ---")

        # 1. Synchronous Think & Broadcast Phase
        for agent_id in range(NUM_AGENTS):
            if agent_id == murderer_id:
                sys_prompt = clues[agent_id]
            else:
                sys_prompt = (
                    f"{clues[agent_id]}\n"
                    f"Round {r} of {MAX_ROUNDS}. There are 9 players (0-8): 8 detectives (each saw 1 other detective) and 1 murderer.\n"
                    f"HOW TO CATCH THE MURDERER:\n"
                    f"1. Share your alibi and repeat all alibis you have heard from neighbors.\n"
                    f"2. Watch for lies: The murderer will claim someone saw them, or accuse an innocent player. "
                    f"If Player X claims Player Y saw them, check if Player Y actually confirms it!\n"
                    f"3. Always set 'accuse' to your current top suspect (0-8, not yourself).\n"
                    f"4. Set 'ready' to false until Round 4+, and only set 'ready' to true once you have at least 6 alibis."
                )
            out = query_llm_agent(sys_prompt, memories[agent_id])
            latest_outputs[agent_id] = out
            round_messages[agent_id] = out.message_to_neighbors
            if r >= 4 and out.ready and len(out.known_alibis) >= 6:
                ready_count += 1

            if verbose:
                role_tag = "MURDERER" if agent_id == murderer_id else "Detective"
                neighbors = [n for n in range(NUM_AGENTS) if adj[agent_id, n] == 1]
                print(
                    f"[P{agent_id} | {role_tag}] -> Neighbors {neighbors}\n"
                    f"   Said:    \"{out.message_to_neighbors}\"\n"
                    f"   Alibis:  {out.known_alibis}\n"
                    f"   Accuse:  P{out.accuse} | Ready: {out.ready}"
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
                print(f"\n>> Quorum reached ({ready_count}/{NUM_AGENTS} ready). Stopping early!")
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
            majority_correct = 50.0

    clue_scores = []
    for d in detectives:
        alibi_text = " ".join(latest_outputs[d].known_alibis).lower()
        found = sum(
            1 for (a, b) in true_pairs if str(a) in alibi_text and str(b) in alibi_text
        )
        clue_scores.append(found / len(true_pairs))
    avg_clue_score = 30.0 * (sum(clue_scores) / len(clue_scores))
    time_penalty = 3.0 * rounds_elapsed
    total_fitness = majority_correct + avg_clue_score - time_penalty

    if verbose:
        print("\n" + "-" * 60)
        print(f"JUDGE VERDICT (Rounds: {rounds_elapsed}/{MAX_ROUNDS})")
        print(f"Detective Votes: {votes} -> Majority Pick: P{top_suspect} (Actual Murderer: P{murderer_id})")
        print(f"Score Breakdown -> Culprit: +{majority_correct:.1f} | Clues: +{avg_clue_score:.1f} | Time: -{time_penalty:.1f}")
        print(f"TOTAL FITNESS: {total_fitness:.2f}")
        print("-" * 60 + "\n")

    return total_fitness


def evaluate_network(adj: np.ndarray, murderer_seeds: List[int]) -> float:
    """Evaluates a topology across multiple fixed murderer placements to reduce variance."""
    scores = [run_episode(adj, m_id) for m_id in murderer_seeds]
    return float(np.mean(scores))


# ==========================================
# 6. EVOLUTIONARY SEARCH LOOP
# ==========================================
def run_evolution():
    # Fixed murderer placements per generation for fair head-to-head comparison
    eval_murderers = [0, 4, 8]  # Corner, center, opposite corner

    # 1. Evaluate Fixed 3x3 Baseline
    baseline_adj = create_3x3_grid_adj()
    baseline_fitness = evaluate_network(baseline_adj, eval_murderers)
    print(f"Baseline 3x3 Grid Fitness (E={EDGE_BUDGET}): {baseline_fitness:.2f}")

    # 2. Initialize Population via Edge-Swap Mutations of the Grid
    population = [baseline_adj.copy()]
    while len(population) < POP_SIZE:
        mutated = mutate_edge_swap(mutate_edge_swap(baseline_adj))
        population.append(mutated)

    # 3. Evolve Topologies
    for gen in range(1, GENERATIONS + 1):
        scored_pop = []
        for idx, net in enumerate(population):
            fit = evaluate_network(net, eval_murderers)
            scored_pop.append((fit, net))

        # Sort descending by fitness
        scored_pop.sort(key=lambda x: x[0], reverse=True)
        best_fit, best_net = scored_pop[0]
        mean_fit = np.mean([x[0] for x in scored_pop])

        print(f"Gen {gen:02d} | Best Fitness: {best_fit:.2f} | Mean Fitness: {mean_fit:.2f}")

        # Elitism: carry top networks unchanged
        next_population = [copy.deepcopy(scored_pop[i][1]) for i in range(ELITISM_COUNT)]

        # Tournament Selection + Edge-Swap Mutation
        while len(next_population) < POP_SIZE:
            # Pick 2 random candidates, take the fitter parent
            c1, c2 = random.sample(scored_pop, 2)
            parent = c1[1] if c1[0] >= c2[0] else c2[1]
            child = mutate_edge_swap(parent)
            next_population.append(child)

        population = next_population

    print("\nEvolution Complete. Best Evolved Adjacency Matrix:")
    print(scored_pop[0][1])

    # Inpsect the best episode after evolution:
    best_net = scored_pop[0][1]
    # print("\nReplaying Best Evolved Network with Full Transcript:")
    # run_episode(best_net, murderer_id=4, verbose=True)


if __name__ == "__main__":
    grid = create_3x3_grid_adj()
    run_episode(grid, murderer_id=4, verbose=True)