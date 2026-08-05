# System Documentation — DNA Tiles AI

## Scientific background

DNA tile self-assembly is a model of computation in which short synthetic DNA
strands spontaneously organise into two-dimensional lattices.  Each tile type
has four "sticky ends" (glues) that bind complementary sequences on neighbouring
tiles.  By designing the glue sequences, a programmer can encode arbitrary
Boolean logic: the tile that binds at each grid position is uniquely determined
by its local context, implementing a logic gate.

This project implements the **kinetic Tile Assembly Model (kTAM)** introduced
by Winfree (1998).  In kTAM, tile attachment and detachment are stochastic,
governed by thermodynamic rates:

    k_on  = k_f · c_i                             (attachment)
    k_off = k_f · c_i · exp(−β · E_total)        (detachment)

A tile with E_total = 0 (no matching neighbours) detaches with near-certainty;
a tile with two or more matching bonds (E_total > 3) is effectively permanent
at β=2.5.  This creates an error-correction mechanism: wrong tiles occupy
positions briefly, detach, and are replaced by correct ones from the soup.

---

## System architecture

```
┌─────────────────────────────────────────────────────┐
│                 User / SLM Orchestrator             │
│  Natural language task → algorithm selection        │
│  → tile pool design → fitness function → launch EA  │
└──────────────────────┬──────────────────────────────┘
                       │ tile pool + fitness config
                       ▼
┌─────────────────────────────────────────────────────┐
│               EA Agent (evolutionary_agent_env_v3)  │
│  Population: SLM-designed tile pool (copies × 5)   │
│  Optimises: glue STRENGTHS (identities fixed)       │
│  Fitness:   kTAM simulation on 4 random inputs      │
│  Saves:     valid_dict/tiles_ea_{n}bit.py           │
└──────────────────────┬──────────────────────────────┘
                       │ best tile set + target grid
                       ▼
┌─────────────────────────────────────────────────────┐
│               DDQN Agent (DQN_agent_env_v2_1)       │
│  Env: TileAssemblyEnv (Mesa + kTAM)                │
│  Action: place tile at valid position               │
│  Reward: glue energy + sorted output correctness    │
│  Saves:  trained_models/dqn_ea_{bits}_{n}bit.pth   │
└──────────────────────┬──────────────────────────────┘
                       │ trained policy
                       ▼
┌─────────────────────────────────────────────────────┐
│               kTAM Simulator (tile_assembly_ktam)   │
│  Grid: n rows × (n+2) columns (Mesa MultiGrid)     │
│  Physics: β=2.5, k_f=1.0, c_i=10, rightward growth│
└─────────────────────────────────────────────────────┘
```

---

## Layer 1 — kTAM Simulator (`tile_assembly_ktam.py`)

**Purpose:** Physically simulate the self-assembly of DNA tiles.

**Grid geometry:**
- Width = n + 2 columns (seed column + n comparator stages + output column)
- Height = n rows (one per input bit)
- Growth direction: strictly +x (rightward), matching the biological model
  where assembly grows from a nucleating seed structure

**Seed column (x=0):** Permanent tiles placed at initialisation.
- `Seed0` at row y encodes input bit 0 (E-glue = `S_b0`)
- `Seed1` at row y encodes input bit 1 (E-glue = `S_b1`)
- These tiles are `permanent=True` and never detach.

**Comparator columns (x=1 to n):** Evolved tiles.  Each column implements
one stage of the sorting algorithm.

**Output column (x=n+1):** Pass-through tiles that read the final sorted bit
from the last comparator stage and encode it as `Out0_E` or `Out1_E`.
`score_correctness()` reads these E-glues to determine the sorted output.

**Files consumed:** tile set dict from `valid_dict/`  
**Called by:** `run_simulation()` in `fitness_primitives.py`, `TileAssemblyEnv`
in `DQN_agent_env_v2_1.py`, verification in `evolutionary_agent_env_v3.py`

---

## Layer 2 — Tile Logic Design (`evolutionary_agent_env_v3.py`)

**Purpose:** Encode the sorting algorithm as a tile pool for the EA to tune.

### Comparator gate encoding (odd-even transposition sort)

Each comparator pair (lower row y, upper row y+1) at column c uses:

    lower row output = AND(bit_y, bit_{y+1}) = min   (sort to bottom)
    upper row output = OR(bit_y, bit_{y+1})  = max   (sort to top)

Four **comparison-result signals** on the N/S faces create cooperative
2-bond stability for correct tile pairs:

| Signal  | Scenario                          | AND output | OR output |
|---------|-----------------------------------|------------|-----------|
| `V_s00` | lower=0, upper=0                  | 0          | 0         |
| `V_s01` | lower=0, upper=1 (already sorted) | 0          | 1         |
| `V_s10` | lower=1, upper=0 (SWAP needed)    | 0          | 1         |
| `V_s11` | lower=1, upper=1                  | 1          | 1         |

The correct AND tile at (c, y) and the correct OR tile at (c, y+1) for the
same input scenario both carry the same signal (e.g. `V_s10`), so:
- Correct AND: W-bond + N-bond = 2 bonds → essentially permanent
- Correct OR:  W-bond + S-bond = 2 bonds → essentially permanent
- Wrong tile (wrong E-glue, mismatched signal): W-bond only → unstable → detaches

**`build_sorting_network_tiles(n_bits, copies=5)`** is the SLM-provided tile
pool builder for sorting.  Future algorithms require a new builder function;
the EA and DDQN pipelines are reused unchanged.

### Stage structure (n=4 bits)

| Column | Stage | Comparator pairs | Pass-through rows |
|--------|-------|------------------|-------------------|
| 1      | 0 (even) | (0,1), (2,3) | — |
| 2      | 1 (odd)  | (1,2)        | 0, 3 |
| 3      | 2 (even) | (0,1), (2,3) | — |
| 4      | 3 (odd)  | (1,2)        | 0, 3 |
| 5      | output | — | all |

**Saved to:** `valid_dict/tiles_ea_{n}bit.py`  
**Contains:** `tile_set`, `input_bits`, `target_grid`  
**Used by:** DDQN training in `DQN_agent_env_v2_1.py`, evaluation, orchestrator

---

## Layer 3 — EA Agent (`evolutionary_agent_env_v3.py`, `evolve()`)

**Purpose:** Optimise glue strengths so the correct tile configuration
assembles stably and wrong tiles are replaced efficiently.

**Population:** 72 individuals, each a fresh call to `build_sorting_network_tiles`
with independently randomised strengths in [2.0, 2.4] for W-glues and
[1.5, 2.4] for E, N, S glues.

**Fitness evaluation:**
- 1 trial × 4 random inputs (always including `verify_input=[0,1,0,1]`)
- Each input: 500 kTAM steps, 30 idle steps
- Score = weighted average of correctness (0.50), output_fill (0.10),
  assembly_fill (0.40)

**Selection:** Top 20% (14 elites) → crossover (column-respecting) + strength
mutation (drift ±0.15 per glue, clamped to [0.6, 2.4]).

**Early stop:** Triggers at fitness ≥ 0.999 — with designed tiles, this occurs
at gen 0–5 in most attempts.

**Verification (run_until_complete):**
1. Run kTAM for 800 steps / 50 idle with `verify_input=[0,1,0,1]`
2. Check `is_grid_complete` → check `score_correctness ≥ 1.0`
3. Run `_verify_sorting` on all 2^n=16 inputs (800 steps each)
4. Save to `valid_dict/tiles_ea_{n}bit.py`

**Files read:** nothing (tiles generated from scratch)  
**Files written:** `valid_dict/tiles_ea_{n}bit.py`  
**Called by:** `orchestrator.py → solve()`

---

## Layer 4 — DDQN Agent (`DQN_agent_env_v2_1.py`)

**Purpose:** Learn a policy that physically places tiles to reproduce the
EA-verified target lattice.

**Environment (`TileAssemblyEnv`):**
- Observation: 2-channel grid (channel 0: tile index, channel 1: E-glue bit)
- Action: place tile t at position (x, y) — rightward-only, W-glue must match
  left neighbour's E-glue
- After each placement: 5 kTAM equilibration steps (thermodynamic feedback)
- Reward: `min(glue_energy, 4.0)` per placement + terminal
  `50 · correctness + 30 · fill` at episode end

**Network:** Dueling MLP (1024→512 shared features, separate value/advantage
streams) — flat architecture handles 2×4×4 = 32-element input.

**Training:** `train_policy_for_target(env, episodes, seed)` — fresh agent
each time; no warm-start from old models.

**Files read:** tile set from `valid_dict/tiles_ea_{n}bit.py` (via env setup)  
**Files written:** `trained_models/dqn_ea_{bits}_{n}bit.pth`  
**Called by:** `orchestrator.py → train_and_evaluate()` or `sweep_and_select()`

---

## Layer 5 — Orchestrator (`orchestrator.py`, `orchestrator_main.py`)

**Purpose:** Top-level pipeline connecting all components.

**Flow:**
```
parse_task(natural language)
    → run_until_complete()        [EA layer]
    → run_deterministic_simulation()
    → train_and_evaluate()        [DDQN layer]  OR  sweep_and_select()
    → report_results()
```

**`sweep_and_select()`:** Runs 4 hyperparameter configs in sequence
(gamma × epsilon_decay × ktam_equil_steps), evaluates each greedily,
saves the winning model.  Hooks for W&B sweep controller marked `WANDB_HOOK`.

**`_build_env()`:** Shared env factory — ensures tile pool and grid dimensions
are consistent between EA and DDQN layers.

**Files read:** `valid_dict/tiles_ea_{n}bit.py`  
**Files written:** `trained_models/dqn_ea_{bits}_{n}bit.pth`,
`valid_dict/tiles_ea_{n}bit.py`

---

## Data flow summary

```
orchestrator_main.py
    │ user input (n bits, episodes, generations)
    ▼
orchestrator.py → run_until_complete()
    │ calls evolve() → fitness_primitives.run_simulation()
    │                   tile_assembly_ktam.TileAssemblyModel
    │ saves: valid_dict/tiles_ea_4bit.py
    ▼
orchestrator.py → train_and_evaluate()  (or sweep_and_select)
    │ loads: valid_dict/tiles_ea_4bit.py  (via _build_env)
    │ calls: DQN_agent_env_v2_1.train_policy_for_target()
    │         uses: TileAssemblyEnv → TileAssemblyModel
    │ saves: trained_models/dqn_ea_0101_4bit.pth
    ▼
report_results() → terminal output
```

---

## Future plans

### SLM integration (item 6 on roadmap)

The SLM will replace the hardcoded `build_sorting_network_tiles()` call.
For a natural language task like *"sort 6 bits"* or *"compute XOR of 4 bits"*:
1. SLM parses the algorithm type and n
2. SLM generates or selects a `build_*_tiles(n, copies)` function
3. SLM writes a custom `fitness_config` dict (weights for correctness, fill, etc.)
4. SLM passes both to `orchestrator.solve()` via `fitness_config` parameter

The EA, DDQN, and kTAM layers are algorithm-agnostic — only the tile pool
builder changes per algorithm.

### Extending to new algorithms

Add a `build_xor_tiles(n, copies)` function that:
- Encodes XOR gate logic as N/S signals (different from AND/OR)
- Uses the same glue vocabulary infrastructure
- Plugs into the same `evolve()` call without any other changes

### Weights & Biases (`orchestrator.py`)

Every training sweep and evaluation metric has a `WANDB_HOOK` comment.
Install `wandb` and replace those lines with `_wandb.log(...)` calls to get
full experiment tracking.  The `_wandb_log()` helper is the single call site.

### Scaling beyond 4 bits

Increasing n requires:
- `build_sorting_network_tiles(n)` — O(n²) tiles, scales automatically
- DDQN observation space grows with grid size — flat MLP may need CNN upgrade
  for n > 6
- Verification `_verify_sorting` runs 2^n inputs — feasible up to n=8 (256
  inputs); beyond that, statistical sampling should replace exhaustive check

### Error-rate analysis

Future work: measure per-position error rates as a function of β, glue
strength distribution, and number of kTAM steps.  This would allow automated
parameter selection based on the algorithm's complexity.
