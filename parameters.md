# Parameter Reference

All numerical values used in the system, with scientific justification.

---

## kTAM Physics (`tile_assembly_ktam.py`)

### `beta = 2.5`
Inverse-temperature / energy-scale factor in the kTAM detachment rule:

    k_off = k_f · c_i · exp(−β · E_total)

A tile with one bond of strength 1.8 and β=2.5:
- `k_off = 10 · exp(−4.5) ≈ 0.11 /step`  → mean lifetime ≈ 9 steps  

A tile with two bonds (total strength 3.6) and β=2.5:
- `k_off = 10 · exp(−9.0) ≈ 0.00012 /step` → mean lifetime ≈ 8 300 steps

The ratio (≈ 73 000×) provides strong selection pressure: correct 2-bond tiles
are effectively permanent while 1-bond wrong tiles cycle out quickly.

β=2.5 sits in the centre of the experimentally calibrated range (1.5–3.5) from
Winfree 1998 and subsequent DNA tile papers.  Higher β makes error correction
slower because wrong tiles last too long; lower β destabilises everything.

### `k_f = 1.0`
Forward rate constant (arbitrary units).  Combined with `conc_unit` and
`delta_t`, it sets the overall time scale of the simulation.  Only the ratio
`k_on / k_off` (i.e. β) matters for thermodynamic equilibrium; k_f scales
both rates identically and does not affect correctness of the assembly.

### `delta_t = 1.0`
Simulation time step (arbitrary units).  Each "step" of the Mesa model
corresponds to one kTAM event attempt.  Setting delta_t=1.0 makes the
per-step probabilities numerically equal to the rates.

### `conc_unit = 1e-3`
Converts soup tile count to concentration: `c_i = count × conc_unit`.
With soup initialised at 10 000 copies per tile type:
`c_i = 10 000 × 1e-3 = 10 (arbitrary concentration units)`
This gives `k_on = k_f · c_i = 10 /step`, meaning attachment is fast
(p_attach ≈ 1 − exp(−10) ≈ 1.0).  Attachment is essentially certain whenever
a tile type with a matching glue is available in the soup.

### `soup = 10 000 copies per tile type`
Large enough that depletion effects are negligible across a 20–40 cell grid
(even if every copy of one tile type attached, 10 000 provides orders of
magnitude excess).

### `max_idle_steps = 80` (model default)
The simulation stops if no new tile attaches for this many consecutive steps.
Overridden to 50 in fitness evaluation and 500 in long verification runs.

---

## EA Parameters (`evolutionary_agent_env_v3.py`)

### `pop_size = 72`
Population size.  Chosen as a multiple of typical CPU core counts (8, 12, 16)
so `ProcessPoolExecutor` distributes work evenly.  72 = 8 × 9 = 6 × 12.
Rule of thumb: ≥ 5 × number of free parameters.  For n=4 bits, the free
parameters are glue strengths (~40); 72 provides roughly 1.8 individuals per
degree of freedom — adequate for strength-only optimisation.

### `generations = 100`
Maximum generations before the attempt is abandoned.  With designed tiles
(Option B architecture), early stopping at fitness ≥ 0.999 typically triggers
at gen 0–10, so 100 generations is never reached in practice.

### `GLUE_MIN = 0.6`, `GLUE_MAX = 2.4`
Strength bounds in arbitrary energy units.  Physical interpretation with β=2.5:
- At minimum (0.6): `k_off ≈ 0.084 /step` — very unstable, detaches every ~12 steps
- At maximum (2.4): `k_off ≈ 0.003 /step` — detaches every ~330 steps

Minimum of 0.6 is kept to allow wrong tiles to be identified and replaced.
Maximum of 2.4 is chosen so that a 2-bond tile (total ≈ 4.8) has:
`k_off = 10 · exp(−12) ≈ 6e-6 /step` — essentially permanent.

### `GLUE_MUT_STEP = 0.15`
Maximum per-mutation strength drift.  Chosen to be ~6% of the full
[0.6, 2.4] range per mutation.  Larger steps speed convergence but increase
the chance of overshooting a local optimum.

### `GLUE_ID_MUT_RATE = 0.0`
Identity mutation rate.  Set to 0 because the SLM provides tile logic (glue
identities encode AND/OR comparator gates).  EA must not corrupt the logic.
Set to 0.15 when running the legacy random-search mode.

### `ea_max_steps = 500`, `ea_idle_steps = 30`
kTAM simulation budget per individual per fitness evaluation.  500 steps is
sufficient to fill a 4×6 grid (~50 steps) and allow error correction (~200
steps) within the fitness window.  max_idle=30 stops simulation once the
grid stabilises (no new attachments for 30 consecutive steps).

### `n_sample_inputs = 4`
Number of random input bit patterns sampled per fitness evaluation.
With 4 of the 2^4=16 possible inputs (including `verify_input` as first),
the fitness signal covers a balanced cross-section of the sorting network's
input space.

### `copies = 5` (in `build_sorting_network_tiles`)
Each logical tile type is instantiated 5 times with independently
randomised strengths.  This creates 5 competing copies in the soup, providing
the EA with diverse initial strengths to select from across the population.

---

## Fitness Weights (`DEFAULT_FITNESS_CONFIG`)

| Metric | Weight | Rationale |
|---|---|---|
| `correctness` | 0.50 | Primary objective: output column encodes sorted bits |
| `output_fill` | 0.10 | Penalises incomplete output column |
| `assembly_fill` | 0.40 | Strong gradient even when assembly stalls before output |
| `tile_efficiency` | 0.00 | Disabled: tile count is fixed by design |
| `no_deadlock` | 0.00 | Disabled: stub metric, always 1.0 |

Weights sum to 1.0 to keep scores in [0, 1].  `assembly_fill` has a high
weight (0.40) because early-generation tile sets often fail to fill intermediate
columns; this metric provides gradient signal before any output tiles appear.

---

## DDQN Parameters (`DQN_agent_env_v2_1.py`)

### `gamma = 0.995`
Discount factor.  High (near 1) because the terminal reward (sorted output)
comes at the end of a multi-step episode; lower values would underweight it.
0.995 was the best empirical value across ablations.

### `lr = 5e-4`
Adam learning rate.  Standard choice for Dueling DQN on discrete action spaces.

### `batch_size = 128`
Experience replay batch size.  128 balances gradient variance and memory
throughput.  256 was empirically worse; 64 was also worse.

### `memory_size = 50 000`
Replay buffer capacity.  Enough to store ~250 full episodes (each ≈ 200
steps), providing a diverse training distribution.

### `epsilon = 1.0 → 0.02` (decay 0.995 per episode)
ε-greedy exploration schedule.  Starts fully random, decays to 2% minimum.
Decay of 0.995 means ε halves every ~139 episodes.

### `ktam_equil_steps = 5`
Number of kTAM physics steps run after each tile placement action.  5 steps
allow immediate thermodynamic feedback (e.g., a weakly bonded tile detaches
before the next observation) without making each RL step too slow.
