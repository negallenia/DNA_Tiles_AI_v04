import random
import os
import itertools
import pickle
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Optional
from tile_assembly_ktam import TileAssemblyModel
from fitness_primitives import (
    run_simulation, score_correctness, score_output_fill, score_assembly_fill,
    score_tile_efficiency, score_no_deadlock, SEED_TILES,
)

# assembly_fill gives gradient even when the assembly stalls before the output column;
# without it, most random tile sets score 0 and selection has nothing to work with.
DEFAULT_FITNESS_CONFIG = {
    "correctness":    0.50,
    "output_fill":    0.10,
    "assembly_fill":  0.40,
    "tile_efficiency": 0.0,
    "no_deadlock":    0.0,
}

# ======================================================
# Global Parameters
# ======================================================

SEED = 45
random.seed(SEED)


# Top-level so ProcessPoolExecutor can pickle it on Windows
def _eval_individual(args):
    tiles, input_bits, config, steps, idle_steps, seed, verify_input = args
    return fitness(tiles, input_bits, config, steps, idle_steps,
                   rng_seed=seed, n_trials=1, n_sample_inputs=4,
                   verify_input=verify_input)

input_bits = [0, 1, 1, 0]
pop_size = 72
generations = 100
max_steps = 5000
extra_factor = 2.0

GLUE_MIN = 0.6
GLUE_MAX = 2.4
GLUE_MUT_STEP = 0.15   # slightly wider drift: EA only tunes strengths now, not identities
GLUE_ID_MUT_RATE = 0.0  # SLM provides tile logic; EA optimises strengths only

# ======================================================
# Glue vocabulary
# ======================================================

# Seed E-glues carry the input bit value into column 1.
SEED_GLUES = ["S_b0", "S_b1"]
OUTPUT_GLUES = ["Out0_E", "Out1_E"]

# ---- Designed N/S comparison-result signals ----
# Each signal encodes a UNIQUE (lower_input_bit, upper_input_bit) scenario.
# The same signal is used by BOTH the AND tile (lower row) and the OR tile
# (upper row) for that scenario.  This creates cooperative 2-bond stability:
#   correct AND tile: W-bond + N-bond (signal matches OR partner's S-bond)
#   correct OR  tile: W-bond + S-bond (signal matches AND partner's N-bond)
# Wrong tiles (wrong E-glue) don't have the matching signal → only W-bond
# → thermodynamically unstable → kTAM eventually replaces them.
#
# [Q4] Changing the sorting algorithm (e.g. Batcher, bubble-sort variant)
# only changes which row pairs are listed in _odd_even_pairs().
# These 4 signals, and the AND/OR tile logic, remain unchanged.
COMP_SIGNALS = {
    (0, 0): "V_s00",   # both inputs 0  → AND=0, OR=0
    (0, 1): "V_s01",   # lower=0,upper=1 → already sorted, AND=0, OR=1
    (1, 0): "V_s10",   # lower=1,upper=0 → SWAP needed, AND=0, OR=1
    (1, 1): "V_s11",   # both inputs 1  → AND=1, OR=1
}
# Pass-through signal for rows not in a comparator pair in a given stage.
PASS_SIGNAL = {0: "V_p0", 1: "V_p1"}

# All vertical glue identities in use (for completeness; not randomly mutated).
VERTICAL_GLUES = list(COMP_SIGNALS.values()) + list(PASS_SIGNAL.values())

# ======================================================
# Designed Sorting Network Tile Builder
# ======================================================
#
# [Q2] n+2 columns IS sufficient with a designed pool:
#   col 0:        seeds (input bits)
#   cols 1..n:    exactly n comparator stages of odd-even transposition sort
#   col n+1:      output (reads sorted bits from final comparator stage)
# The 2n+2 proofreading width was only needed when random search required
# extra stages to accidentally implement correct logic.  With designed tiles
# every stage is correct by construction.
#
# [Q3] This is NOT hardcoding bits.  The pool contains tiles for ALL 4 possible
# (lower_bit, upper_bit) combinations at every comparator position.  Which tiles
# actually ATTACH is determined entirely by the seed column (input_bits).  Give
# a different input and a different subset of tiles stabilises, producing the
# correct sorted output for that input.  The tile pool encodes the ALGORITHM
# (sorting); the seeds encode the INPUT.

def _odd_even_pairs(n: int, stage: int) -> list:
    """Row pairs (lower_y, upper_y) compared in this stage (0-indexed).
    Even stages: (0,1),(2,3),...   Odd stages: (1,2),(3,4),...
    Swap only these pairs to use a different sorting algorithm.
    """
    start = 0 if stage % 2 == 0 else 1
    return [(r, r + 1) for r in range(start, n - 1, 2)]


def _w_glue(col: int, bit: int) -> str:
    """W-glue for a tile in column col that reads the given bit value."""
    return (f"S_b{bit}" if col == 1
            else f"C{col - 1}_b{bit}")


def _e_glue(col: int, bit: int, is_output: bool) -> str:
    """E-glue for a tile in column col that outputs the given bit value."""
    return f"Out{bit}_E" if is_output else f"C{col}_b{bit}"


def _and_tiles(col: int, lower_y: int, is_output: bool, copies: int) -> List[Dict]:
    """Tiles for the lower row of a comparator pair — outputs AND = min.

    One tile type per (lower_bit, upper_bit) combination (4 tiles total).
    Each tile carries the unique comparison-result signal COMP_SIGNALS[(lb, ub)]
    on its N-face.  Only the correct AND tile (correct E-glue = lb AND ub) has
    a signal that matches its OR partner's S-face → both get 2-bond stability.
    """
    tiles = []
    for lb in [0, 1]:
        for ub in [0, 1]:
            sig = COMP_SIGNALS[(lb, ub)]
            out = lb & ub
            for k in range(copies):
                tiles.append({
                    "name": f"AND_c{col}_y{lower_y}_lb{lb}_ub{ub}_k{k}",
                    "glues": {
                        "W": (_w_glue(col, lb),       round(random.uniform(2.0, 2.4), 1)),
                        "E": (_e_glue(col, out, is_output), round(random.uniform(1.5, 2.4), 1)),
                        "N": (sig,                   round(random.uniform(1.0, 2.0), 1)),
                        "S": (PASS_SIGNAL[lb],        round(random.uniform(0.5, 1.5), 1)),
                    },
                    "role": "output" if is_output else "comparator",
                    "column": col,
                })
    return tiles


def _or_tiles(col: int, upper_y: int, is_output: bool, copies: int) -> List[Dict]:
    """Tiles for the upper row of a comparator pair — outputs OR = max.

    S-face carries COMP_SIGNALS[(lb, ub)] matching the AND partner's N-face.
    N-face carries PASS_SIGNAL for the pass-through row above (if any).
    """
    tiles = []
    for lb in [0, 1]:
        for ub in [0, 1]:
            sig = COMP_SIGNALS[(lb, ub)]
            out = lb | ub
            for k in range(copies):
                tiles.append({
                    "name": f"OR_c{col}_y{upper_y}_lb{lb}_ub{ub}_k{k}",
                    "glues": {
                        "W": (_w_glue(col, ub),       round(random.uniform(2.0, 2.4), 1)),
                        "E": (_e_glue(col, out, is_output), round(random.uniform(1.5, 2.4), 1)),
                        "S": (sig,                   round(random.uniform(1.0, 2.0), 1)),
                        "N": (PASS_SIGNAL[ub],        round(random.uniform(0.5, 1.5), 1)),
                    },
                    "role": "output" if is_output else "comparator",
                    "column": col,
                })
    return tiles


def _pass_tiles(col: int, row_y: int, is_output: bool, copies: int) -> List[Dict]:
    """Tiles for a row not in any comparator pair this stage — passes bit through.

    N and S both carry PASS_SIGNAL so adjacent AND/OR tiles can bond to them
    and gain a second bond (improving stability of comparator tiles as well).
    """
    tiles = []
    for bit in [0, 1]:
        sig = PASS_SIGNAL[bit]
        for k in range(copies):
            tiles.append({
                "name": f"PT_c{col}_y{row_y}_b{bit}_k{k}",
                "glues": {
                    "W": (_w_glue(col, bit),         round(random.uniform(1.5, 2.4), 1)),
                    "E": (_e_glue(col, bit, is_output), round(random.uniform(1.5, 2.4), 1)),
                    "N": (sig,                       round(random.uniform(0.5, 1.5), 1)),
                    "S": (sig,                       round(random.uniform(0.5, 1.5), 1)),
                },
                "role": "output" if is_output else "comparator",
                "column": col,
            })
    return tiles


def build_sorting_network_tiles(n_bits: int, copies: int = 5) -> List[Dict]:
    """Build the complete tile pool for an n-bit odd-even transposition sort.

    Each call returns a fresh pool with independently randomised glue strengths
    (copies > 1 gives the EA population diversity to optimise from).
    Tile identities are fixed by the sorting-network logic; EA tunes strengths.
    """
    n = n_bits
    tiles = []
    for col in range(1, n + 2):      # columns 1..n = comparator stages; n+1 = output
        is_output = (col == n + 1)
        stage = col - 1              # 0-indexed comparator stage (ignored for output col)

        if is_output:
            # Output column: pass-through tiles read the final sorted bit and
            # write Out0_E / Out1_E.  score_correctness() reads these E-glues.
            for row in range(n):
                tiles.extend(_pass_tiles(col, row, is_output=True, copies=copies))
            continue

        pairs = _odd_even_pairs(n, stage)
        paired_rows = {r for p in pairs for r in p}

        for (r_lower, r_upper) in pairs:
            tiles.extend(_and_tiles(col, r_lower, is_output=False, copies=copies))
            tiles.extend(_or_tiles(col, r_upper,  is_output=False, copies=copies))

        for row in range(n):
            if row not in paired_rows:
                tiles.extend(_pass_tiles(col, row, is_output=False, copies=copies))

    return tiles


# ======================================================
# Legacy random tile generators (kept for reference; no longer used in evolve)
# ======================================================

def _generate_tile_with_glues(role: str, col: int, w_glue: str, e_glue: str) -> Dict:
    """Create a tile with fixed W/E identities; strengths and N/S glues are random."""
    glues = {
        "W": (w_glue, round(random.uniform(1.2, 2.2), 1)),
        "E": (e_glue, round(random.uniform(1.2, 2.2), 1)),
    }
    # N/S glues are mandatory on guaranteed tiles: they carry comparison signals
    # between rows and are the only mechanism for implementing swap/pass logic.
    if role != "output":
        for d in ["N", "S"]:
            glues[d] = (random.choice(VERTICAL_GLUES),
                        round(random.uniform(0.5, 1.8), 1))
    else:
        glues["N"] = (random.choice(VERTICAL_GLUES),
                      round(random.uniform(0.5, 1.8), 1))
    bit_label = e_glue.replace("_E", "") if role == "output" else ""
    return {
        "name": f"Tile_{random.randint(1000,9999)}_{role}{bit_label}",
        "glues": glues,
        "role": role,
        "column": col,
    }


def generate_tile(role: str, col: int) -> Dict:
    glues = {}

    # W-glue must match the E-glue exposed by the previous column
    if col == 1:
        glues["W"] = (random.choice(SEED_GLUES), round(random.uniform(1.2, 2.2), 1))
    else:
        glues["W"] = (random.choice([f"C{col-1}_b0", f"C{col-1}_b1"]),
                      round(random.uniform(1.2, 2.2), 1))

    # E-glue carries the bit value this tile outputs to the next column
    if role == "output":
        glues["E"] = (random.choice(OUTPUT_GLUES), round(random.uniform(1.2, 2.2), 1))
    else:
        glues["E"] = (random.choice([f"C{col}_b0", f"C{col}_b1"]),
                      round(random.uniform(1.2, 2.2), 1))

    # N/S glues for vertical comparator signaling between adjacent rows
    if role != "output":
        for d in ["N", "S"]:
            if random.random() < 0.5:
                glues[d] = (random.choice(VERTICAL_GLUES),
                            round(random.uniform(0.5, 1.8), 1))
    else:
        if random.random() < 0.6:
            glues["N"] = (random.choice(VERTICAL_GLUES),
                          round(random.uniform(0.5, 1.8), 1))

    bit_label = glues["E"][0].replace("_E", "") if role == "output" else ""
    return {
        "name": f"Tile_{random.randint(1000,9999)}_{role}{bit_label}",
        "glues": glues,
        "role": role,
        "column": col
    }

# ======================================================
# Tile Set Generator
# ======================================================

def generate_tile_set(tile_count: int, cols: int) -> List[Dict]:
    """Generate a tile set with guaranteed connectivity coverage.

    For every column c, one tile is created for each (W-bit, E-bit) combination.
    This ensures the kTAM assembly can always proceed regardless of input bits
    and gives the EA a complete comparator vocabulary to evolve from.
    Remaining budget slots are filled with random tiles for diversity.
    """
    tiles = []
    for c in range(1, cols):
        role = "output" if c == cols - 1 else "comparator"
        w_options = SEED_GLUES if c == 1 else [f"C{c-1}_b0", f"C{c-1}_b1"]
        e_options = OUTPUT_GLUES if role == "output" else [f"C{c}_b0", f"C{c}_b1"]

        # Guaranteed: one tile per (W, E) combination — full comparator vocabulary
        guaranteed = []
        for wg in w_options:
            for eg in e_options:
                guaranteed.append(_generate_tile_with_glues(role, c, wg, eg))
        tiles.extend(guaranteed)

        # Fill remaining budget with random tiles for population diversity
        per_col = max(len(guaranteed), tile_count // cols)
        for _ in range(per_col - len(guaranteed)):
            tiles.append(generate_tile(role, c))

    return tiles

# ======================================================
# Fitness Function for LLM model tuned version
# ======================================================

def fitness(evolved_tiles, input_bits, config=DEFAULT_FITNESS_CONFIG,
            max_steps=800, max_idle_steps=50, rng_seed=None,
            n_trials=2, n_sample_inputs=4, verify_input=None):
    """
    Score averaged over n_trials RNG seeds × n_sample_inputs random input patterns.
    If verify_input is provided it is always the first evaluated input so the EA
    directly optimises for the input used in post-evolution verification.
    """
    n = len(input_bits)
    all_inputs = list(itertools.product([0, 1], repeat=n))
    scores = []
    for k in range(n_trials):
        trial_seed = None if rng_seed is None else rng_seed + k * 1000
        rng_local = random.Random(trial_seed)
        if verify_input is not None:
            pool = [inp for inp in all_inputs if list(inp) != verify_input]
            extra = rng_local.sample(pool, min(n_sample_inputs - 1, len(pool)))
            sample = [verify_input] + [list(b) for b in extra]
        else:
            sample = [list(b) for b in rng_local.sample(all_inputs,
                                                          min(n_sample_inputs, len(all_inputs)))]
        input_scores = []
        for bits in sample:
            model = run_simulation(evolved_tiles, bits, max_steps, max_idle_steps,
                                   seed=trial_seed)
            metrics = {
                "correctness":     score_correctness(model, bits),
                "output_fill":     score_output_fill(model),
                "assembly_fill":   score_assembly_fill(model),
                "tile_efficiency": score_tile_efficiency(evolved_tiles),
                "no_deadlock":     score_no_deadlock(model),
            }
            s = sum(weight * metrics.get(key, 0.0) for key, weight in config.items())
            input_scores.append(max(0.0, min(1.0, s)))
        scores.append(sum(input_scores) / len(input_scores))
    return sum(scores) / len(scores)


# ======================================================
# Mutation
# ======================================================

def mutate_tile(tile: Dict) -> Dict:
    t = {"name": tile["name"], "role": tile["role"], "column": tile["column"],
         "glues": {}}
    col = tile["column"]

    for d, (gid, s) in tile["glues"].items():
        if random.random() < GLUE_ID_MUT_RATE:
            if d == "E" and tile["role"] == "output":
                gid = random.choice(OUTPUT_GLUES)
            elif d == "E":
                # bit-flip on non-output E-glue lets the EA discover comparator logic
                gid = random.choice([f"C{col}_b0", f"C{col}_b1"])
            elif d != "W":
                gid = random.choice(VERTICAL_GLUES)

        s += random.uniform(-GLUE_MUT_STEP, GLUE_MUT_STEP)
        s = round(min(max(s, GLUE_MIN), GLUE_MAX), 1)
        t["glues"][d] = (gid, s)

    return t


# ======================================================
# Column-Respecting Crossover
# ======================================================

def crossover(p1: List[Dict], p2: List[Dict]) -> List[Dict]:
    child = []
    cols = sorted(set(t["column"] for t in p1))

    for c in cols:
        src = p1 if random.random() < 0.5 else p2
        child.extend([t for t in src if t["column"] == c])

    return child

# ======================================================
# Tile Count Estimator
# ======================================================

def estimate_tile_count(bits: List[int], extra: float) -> int:
    n = len(bits)
    n_evolved_cols = n + 1   # n comparator stages + 1 output column
    return int(n * n_evolved_cols * extra)

# ======================================================
# Evolution Loop
# ======================================================

def evolve(input_bits,
           pop_size=pop_size,
           generations=generations,
           fitness_config=None,
           ea_max_steps=500,
           ea_idle_steps=30,
           checkpoint_file=None,
           save_every=100,
           verify_input=None):

    if fitness_config is None:
        fitness_config = DEFAULT_FITNESS_CONFIG

    cols = len(input_bits) + 2
    tile_count = estimate_tile_count(input_bits, extra_factor)
    # SLM-designed tile pool: logic is fixed, EA tunes glue strengths only.
    population = [
        build_sorting_network_tiles(len(input_bits), copies=5)
        for _ in range(pop_size)
    ]

    workers = min(os.cpu_count() or 1, pop_size)
    scored = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for gen in range(generations):
            args = [
                (p, input_bits, fitness_config, ea_max_steps, ea_idle_steps,
                 SEED + gen * pop_size + i, verify_input)
                for i, p in enumerate(population)
            ]
            scores = list(pool.map(_eval_individual, args, chunksize=max(1, pop_size // workers)))
            scored = sorted(zip(scores, population), reverse=True, key=lambda x: x[0])

            elites = [p for _, p in scored[:max(2, pop_size // 5)]]
            new_pop = list(elites)

            while len(new_pop) < pop_size:
                p1, p2 = random.sample(elites, 2)
                child = crossover(p1, p2)
                child = [mutate_tile(t) if random.random() < 0.3 else t for t in child]
                new_pop.append(child)

            population = new_pop

            if gen % 5 == 0:
                print(f"Gen {gen:3d} | best {scored[0][0]:.3f} | "
                      f"mean {sum(scores)/len(scores):.3f}")

            if scored[0][0] >= 0.999:
                print(f"  Early stop at gen {gen} — SLM-designed tiles score perfectly.")
                break

    best = scored[0][1]
    return best



# ======================================================
# Save tile dictionary
# ======================================================

def save_tile_dict(filename: str, input_bits: List[int], tile_set: List[Dict], target_grid: List[List[str]]):
    with open(filename, "w") as f:
        f.write(f"input_bits = {input_bits}\n\n")
        f.write("tile_set = [\n")
        for t in tile_set:
            f.write(f"    {t},\n")
        f.write("]\n\n")
        f.write("target_grid = [\n")
        for row in target_grid:
            f.write(f"    {row},\n")
        f.write("]\n")

# ======================================================
    # Multiruns
# ======================================================

def is_grid_complete(target_grid: List[List[Optional[str]]]) -> bool:
    """Check if the target grid is fully populated (no None values)."""
    for row in target_grid:
        if None in row:
            return False
    return True


def _verify_sorting(tile_set: List[Dict], n_bits: int, seed_offset: int = 0) -> bool:
    """Run the simulation on every distinct permutation and check sorting correctness.

    max_steps=2000 gives kTAM error-correction time: wrongly-attached tiles with
    weak bonds detach and are replaced by correct ones over many stochastic steps.
    Returns True only if every input produces a correctly sorted output column.
    """
    for bits in itertools.product([0, 1], repeat=n_bits):
        bits = list(bits)
        model = TileAssemblyModel(
            width=n_bits + 2,
            height=n_bits,
            tile_set=tile_set,
            input_bits=bits,
            max_steps=5000,
            max_idle_steps=500,
        )
        while model.running:
            model.step()
        if score_correctness(model, bits) < 1.0:
            return False
    return True

def run_until_complete(
    input_bits,
    max_attempts: int = 100,
    pop_size: int = 72,
    generations: int = 60,
    extra_factor: float = 2.0,
    fitness_config=None,
    output_filename: str = None,  # defaults to valid_dict/tiles_ea_{n}bit.py
) -> Optional[tuple]:
    """Retry evolution until a fully-populated grid is found.
    Returns (full_tile_set, target_grid) on success, None on failure.
    """
    for attempt in range(max_attempts):
        print(f"Attempt {attempt + 1}/{max_attempts}")
        random.seed(SEED + attempt)

        n = len(input_bits)

        # Use alternating bits [1,0,1,0,...] as canonical verification input.
        # All-zeros input_bits (the sizing placeholder) sorts trivially and gives
        # no useful signal; alternating bits are maximally out-of-order.
        verify_input = [i % 2 for i in range(n)]

        if output_filename is None:
            out_path = os.path.join("valid_dict", f"tiles_ea_{n}bit.py")
        else:
            out_path = output_filename
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)

        best_tiles = evolve(input_bits, pop_size, generations,
                            fitness_config=fitness_config,
                            verify_input=verify_input)

        # Pass-through tiles have W-only bonds and cycle rapidly (mean lifetime ~15 steps at beta=2.5).
        # Run up to N_verify independent simulations; accept the first clean snapshot.
        # max_steps=5000 / idle=500: error correction needs time to converge to 2-bond state.
        N_verify = 5
        accepted_grid = None
        accepted_model = None
        for v in range(N_verify):
            model = TileAssemblyModel(
                width=n + 2,
                height=n,
                tile_set=SEED_TILES + best_tiles,
                input_bits=verify_input,
                max_steps=5000,
                max_idle_steps=500,
                seed=SEED + attempt * 1000 + v,
            )
            while model.running:
                model.step()

            tg = []
            for y in range(model.grid.height):
                row = []
                for x in range(model.grid.width):
                    cell = model.grid.get_cell_list_contents([(x, y)])
                    row.append(cell[0].tile_type if cell else None)
                tg.append(row)

            if is_grid_complete(tg) and score_correctness(model, verify_input) >= 1.0:
                accepted_grid = tg
                accepted_model = model
                break

        if accepted_grid is None:
            print(f"  No clean snapshot in {N_verify} verification runs — retrying...")
            continue

        target_grid = accepted_grid
        model = accepted_model

        # Verify all 2^n input permutations to confirm it's a real sorting network
        full_tile_set = SEED_TILES + best_tiles
        print(f"  Grid complete and {verify_input} sorts correctly. "
              "Verifying all input permutations...")
        if not _verify_sorting(full_tile_set, n):
            print("  Fails on some input permutation — retrying...")
            continue

        save_tile_dict(out_path, verify_input, best_tiles, target_grid)
        print(f"Success on attempt {attempt + 1}! "
              f"Verified sorting network for all {2**n} inputs.")
        print(f"Saved to: {out_path}")
        return full_tile_set, target_grid

    print(f"Failed to find a complete target grid after {max_attempts} attempts.")
    return None



# ======================================================
# Run
# ======================================================

if __name__ == "__main__":
    input_bits = [0, 1, 1, 0]
    run_until_complete(input_bits)

