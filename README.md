# DNA Tiles AI — Architecture and Design Decisions

## Vision

Implement general-purpose DNA tile computing where any algorithm can be
physically encoded into a self-assembling lattice.

The system follows a three-layer orchestration model:

```
Natural language task
        ↓
SLM Orchestrator (strategy, tile logic, fitness function)
        ↓
EA Agent (optimises glue strengths for thermodynamic stability)
        ↓
DDQN Agent (learns to physically assemble the target lattice)
        ↓
kTAM Simulator (Mesa-based kinetic Tile Assembly Model)
```

---

## Architecture Decision: who discovers what

### What the SLM provides
- The **algorithm** to implement (sorting, XOR, counter, …)
- The **tile pool logic**: which glue signals encode the algorithm's gates
  (e.g., AND/OR comparators for sorting, encoded as V_s00/01/10/11 N/S signals)
- The **fitness function**: how to measure whether the assembly succeeded
- The **task parameters**: number of bits, number of comparator stages

For sorting specifically, the SLM encodes an odd-even transposition sort as a
tile pool using `build_sorting_network_tiles()`.  For a future algorithm (XOR
gate, binary counter), a different builder function would be provided.

### What the EA provides
- **Glue strength optimisation**: the tile logic is fixed by the SLM design;
  the EA tunes the thermodynamic parameters (bond energies) that determine
  how stably the correct configuration assembles and how quickly wrong tiles
  are replaced by correct ones (kTAM error correction).
- The EA does **not** rediscover the algorithm.  Searching randomly for
  AND/OR comparator patterns in a space of 8^40+ glue combinations is not
  realistic and was never how tile-based computing works in the literature
  (Winfree 1998, Woods 2019).

### What the DDQN provides
- Learns to **place tiles** for a specific verified target lattice produced by
  the EA+SLM stage.
- Receives the verified target grid as a goal and maximises a physics-aware
  reward (glue binding energy + sorted output correctness).

---

## Tile logic design (sorting)

A comparator in the sorting network uses:
- `min(a, b) = a AND b` (lower row output)
- `max(a, b) = a OR b`  (upper row output)

Four N/S comparison-result signals encode each unique input combination:
- `V_s00` — both bits 0
- `V_s01` — lower=0, upper=1 (already sorted)
- `V_s10` — lower=1, upper=0 (SWAP needed)
- `V_s11` — both bits 1

The correct AND/OR tile pair for a given input scenario both use the **same**
signal, creating cooperative 2-bond stability.  Wrong tiles (wrong E-glue)
use a mismatched signal → only W-bond → thermodynamically unstable →
kTAM replaces them.

For n=4 bits, odd-even transposition sort requires exactly n=4 comparator
stages → grid width = n+2 = 6 columns.  This is per Winfree's theoretical
framework (width = depth + 2).

---

## Current implementation status

1. **kTAM simulator** — Mesa 1.x, beta=2.5/3.0, rightward growth (+x only)
2. **SLM-designed tile pool** — `build_sorting_network_tiles()` encodes
   odd-even transposition sort; identities fixed, only strengths evolved
3. **EA Agent** — optimises glue strengths (GLUE_ID_MUT_RATE=0.0); early
   stops when fitness ≥ 0.999
4. **DDQN Agent** — Dueling Double DQN, trains on the EA-verified target
   lattice with physics-aware reward (kTAM equilibration after each action)
5. **Orchestrator** — parse_task → EA (run_until_complete) → DDQN train →
   evaluate; `use_sweep=True` for hyperparameter sweep

## To do next

6. **SLM integration** — fine-tuned small LM that accepts natural language
   task → selects/generates `build_*_tiles()` function for the algorithm →
   passes tile pool + fitness config to orchestrator
7. **Scale beyond 4 bits** — adjust tile counts and comparator stages
8. **W&B integration** — all sweep configs and eval metrics (hooks marked
   `WANDB_HOOK` in orchestrator.py)
9. **New algorithms** — each new algorithm needs only a new `build_*_tiles()`
   function; EA and DDQN pipeline is reusable unchanged

---

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python orchestrator_main.py
```